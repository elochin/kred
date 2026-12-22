/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Evaluation simulation for Kohonen-RED (KRED), equivalent to kred.tcl and
 * kred-grad.tcl. Supports internal ns-3 comparisons across:
 *   kred, kred-legacy, red, ared, droptail
 * and scenarios:
 *   grad (50->250 linear ramp), step (50/25/100/50/25/100), step-rttvar.
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/kred-queue-disc.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("KredSim");

namespace
{

struct StatsSnapshot
{
    uint64_t rxPkts{0};
    uint64_t enqPkts{0};
    uint64_t deqPkts{0};
    uint64_t deqBytes{0};
    uint64_t dropPkts{0};
    std::vector<uint64_t> sinkRxBytes;
};

struct SummaryStats
{
    double mean{0.0};
    double stdDev{0.0};
    double cv{0.0};
    double outOfRangePct{0.0};
};

SummaryStats
ComputeSummary(const std::vector<double>& vals)
{
    SummaryStats s;
    if (vals.empty())
    {
        return s;
    }
    const double n = static_cast<double>(vals.size());
    const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    s.mean = sum / n;
    double varSum = 0.0;
    for (double v : vals)
    {
        const double d = v - s.mean;
        varSum += d * d;
    }
    s.stdDev = std::sqrt(varSum / n);
    s.cv = (s.mean > 0.0) ? (s.stdDev / s.mean) : 0.0;
    const double lo = s.mean * 0.8;
    const double hi = s.mean * 1.2;
    std::size_t outCnt = 0;
    for (double v : vals)
    {
        if (v < lo || v > hi)
        {
            ++outCnt;
        }
    }
    s.outOfRangePct = 100.0 * static_cast<double>(outCnt) / n;
    return s;
}

double
ComputeJainIndex(const std::vector<double>& rates)
{
    double sum = 0.0;
    double sumSq = 0.0;
    std::size_t active = 0;
    for (double r : rates)
    {
        if (r > 0.0)
        {
            sum += r;
            sumSq += r * r;
            ++active;
        }
    }
    if (active == 0 || sumSq <= 0.0)
    {
        return 0.0;
    }
    return (sum * sum) / (static_cast<double>(active) * sumSq);
}

struct SimCollector
{
    Ptr<QueueDisc> qd;
    Ptr<KredQueueDisc> kredQd;
    std::vector<Ptr<PacketSink>> sinks;
    double warmup{50.0};
    double duration{300.0};
    double sampleInterval{0.1};
    double lastAvgQ{0.0};
    double lastMaxP{0.0};
    bool hasWarmupSnap{false};
    StatsSnapshot warmupSnap;
    StatsSnapshot endSnap;
    std::vector<double> curQSamples;
    std::vector<double> avgQSamples;
    std::vector<double> delayMsSamples;
    std::ofstream traceOut;

    void OnAvgQTrace(double /*oldVal*/, double newVal)
    {
        lastAvgQ = newVal;
    }

    void OnMaxPTrace(double /*oldVal*/, double newVal)
    {
        lastMaxP = newVal;
    }

    void OnSojourn(Time sojourn)
    {
        if (Simulator::Now().GetSeconds() > warmup)
        {
            delayMsSamples.push_back(sojourn.GetSeconds() * 1000.0);
        }
    }

    StatsSnapshot TakeSnapshot() const
    {
        StatsSnapshot snap;
        const QueueDisc::Stats st = qd->GetStats();
        snap.rxPkts = st.nTotalReceivedPackets;
        snap.enqPkts = st.nTotalEnqueuedPackets;
        snap.deqPkts = st.nTotalDequeuedPackets;
        snap.deqBytes = st.nTotalDequeuedBytes;
        snap.dropPkts = st.nTotalDroppedPackets;
        snap.sinkRxBytes.reserve(sinks.size());
        for (const auto& s : sinks)
        {
            snap.sinkRxBytes.push_back(s->GetTotalRx());
        }
        return snap;
    }

    void RecordWarmup()
    {
        warmupSnap = TakeSnapshot();
        hasWarmupSnap = true;
    }

    void RecordEnd()
    {
        endSnap = TakeSnapshot();
    }

    void Sample()
    {
        const double now = Simulator::Now().GetSeconds();
        const double curQ = static_cast<double>(qd->GetInternalQueue(0)->GetNPackets());
        const double avgQ = kredQd ? kredQd->GetQAvg() : lastAvgQ;
        const double maxP = kredQd ? kredQd->GetCurMaxP() : lastMaxP;

        if (traceOut.is_open())
        {
            traceOut << std::fixed << std::setprecision(4) << now << ',' << curQ << ',' << avgQ
                     << ',' << maxP << '\n';
        }
        if (now > warmup && now <= duration)
        {
            curQSamples.push_back(curQ);
            avgQSamples.push_back(avgQ);
        }
        if (now + sampleInterval <= duration + 1e-9)
        {
            Simulator::Schedule(Seconds(sampleInterval), &SimCollector::Sample, this);
        }
    }
};

void
ScheduleWindow(Ptr<Application> app, double startS, double stopS, double simDuration)
{
    if (startS >= simDuration)
    {
        return;
    }
    app->SetStartTime(Seconds(startS));
    app->SetStopTime(Seconds(std::min(stopS, simDuration)));
}

} // namespace

int
main(int argc, char* argv[])
{
    std::string aqm = "kred";
    std::string scenario = "step";
    std::string delay = "30ms";
    std::string bottleneckRate = "5Mbps";
    std::string accessRate = "10Mbps";
    uint32_t queueSize = 200;
    double minTh = -1.0; // auto: 100 for kred/kred-legacy, 50 for red/ared
    double maxTh = 150.0;
    double qW = 0.00008;
    double lInterm = 10.0;
    std::string weightFile = "";
    uint32_t somRows = 25;
    uint32_t somCols = 25;
    uint32_t seed = 1;
    uint32_t run = 1;
    double duration = 300.0;
    double warmup = 50.0;
    double sampleInterval = 0.1;
    std::string traceCsv = "";
    std::string summaryCsv = "";

    CommandLine cmd(__FILE__);
    cmd.AddValue("aqm", "AQM: kred, kred-legacy, red, ared, droptail", aqm);
    cmd.AddValue("scenario", "Traffic scenario: grad, step, step-rttvar", scenario);
    cmd.AddValue("delay", "One-way core link delay", delay);
    cmd.AddValue("bottleneckRate", "Core bottleneck link rate", bottleneckRate);
    cmd.AddValue("accessRate", "Access link rate", accessRate);
    cmd.AddValue("queueSize", "Core bottleneck queue limit in packets", queueSize);
    cmd.AddValue("minTh", "Min threshold in packets (-1 = auto per AQM)", minTh);
    cmd.AddValue("maxTh", "Max threshold in packets", maxTh);
    cmd.AddValue("qW", "RED EWMA weight", qW);
    cmd.AddValue("lInterm", "Inverse of initial max_p", lInterm);
    cmd.AddValue("weightFile", "SOM weight file path for kred/kred-legacy", weightFile);
    cmd.AddValue("somRows", "SOM grid rows", somRows);
    cmd.AddValue("somCols", "SOM grid columns", somCols);
    cmd.AddValue("seed", "ns-3 RNG seed", seed);
    cmd.AddValue("run", "ns-3 RNG run number", run);
    cmd.AddValue("duration", "Simulation duration in seconds", duration);
    cmd.AddValue("warmup", "Warmup duration excluded from statistics (seconds)", warmup);
    cmd.AddValue("sampleInterval", "Queue sampling interval in seconds", sampleInterval);
    cmd.AddValue("traceCsv", "Optional per-sample CSV trace path", traceCsv);
    cmd.AddValue("summaryCsv", "Optional one-row CSV summary path (appends if exists)", summaryCsv);
    cmd.Parse(argc, argv);

    if (warmup >= duration)
    {
        warmup = 0.0;
    }

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    Config::SetDefault("ns3::TcpL4Protocol::SocketType", StringValue("ns3::TcpNewReno"));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(960));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(10485760));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(10485760));
    Config::SetDefault("ns3::TcpSocket::InitialCwnd", UintegerValue(2));
    Config::SetDefault("ns3::TcpSocketBase::UseEcn", StringValue("Off"));

    const bool isKred = (aqm == "kred" || aqm == "kred-legacy");
    const bool isLegacy = (aqm == "kred-legacy");
    if (minTh < 0.0)
    {
        minTh = isKred ? 100.0 : 50.0;
    }

    uint32_t totalFlows = 100;
    if (scenario == "grad")
    {
        totalFlows = 250;
    }
    else if (scenario == "step" || scenario == "step-rttvar")
    {
        totalFlows = 100;
    }
    else
    {
        NS_ABORT_MSG("Unknown scenario: " << scenario);
    }

    NodeContainer sources;
    sources.Create(totalFlows);
    NodeContainer sinks;
    sinks.Create(totalFlows);
    NodeContainer core;
    core.Create(2);

    InternetStackHelper stack;
    stack.Install(sources);
    stack.Install(sinks);
    stack.Install(core);

    Ipv4AddressHelper addr;
    addr.SetBase("10.0.0.0", "255.255.255.252");

    PointToPointHelper coreP2p;
    coreP2p.SetDeviceAttribute("DataRate", StringValue(bottleneckRate));
    coreP2p.SetChannelAttribute("Delay", StringValue(delay));
    coreP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));
    NetDeviceContainer coreDevs = coreP2p.Install(core);

    TrafficControlHelper tchFifo;
    tchFifo.SetRootQueueDisc("ns3::FifoQueueDisc",
                             "MaxSize",
                             QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, queueSize)));

    QueueDiscContainer coreFwdQds;
    if (aqm == "kred" || aqm == "kred-legacy")
    {
        TrafficControlHelper tch;
        tch.SetRootQueueDisc("ns3::KredQueueDisc",
                             "MaxSize",
                             QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, queueSize)),
                             "MinTh",
                             DoubleValue(minTh),
                             "MaxTh",
                             DoubleValue(maxTh),
                             "QW",
                             DoubleValue(qW),
                             "LInterm",
                             DoubleValue(lInterm),
                             "MeanPktSize",
                             UintegerValue(1000),
                             "Gentle",
                             BooleanValue(true),
                             "LinkBandwidth",
                             DataRateValue(DataRate(bottleneckRate)),
                             "LinkDelay",
                             TimeValue(Time(delay)),
                             "Legacy",
                             BooleanValue(isLegacy),
                             "SomRows",
                             UintegerValue(somRows),
                             "SomCols",
                             UintegerValue(somCols),
                             "TrainSteps",
                             IntegerValue(-1),
                             "Interval",
                             TimeValue(Seconds(0.0)),
                             "WeightFile",
                             StringValue(weightFile));
        coreFwdQds = tch.Install(coreDevs.Get(0));
    }
    else if (aqm == "red")
    {
        TrafficControlHelper tch;
        tch.SetRootQueueDisc("ns3::RedQueueDisc",
                             "MaxSize",
                             QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, queueSize)),
                             "MinTh",
                             DoubleValue(minTh),
                             "MaxTh",
                             DoubleValue(maxTh),
                             "QW",
                             DoubleValue(qW),
                             "LInterm",
                             DoubleValue(lInterm),
                             "MeanPktSize",
                             UintegerValue(1000),
                             "Gentle",
                             BooleanValue(true),
                             "LinkBandwidth",
                             DataRateValue(DataRate(bottleneckRate)),
                             "LinkDelay",
                             TimeValue(Time(delay)));
        coreFwdQds = tch.Install(coreDevs.Get(0));
    }
    else if (aqm == "ared")
    {
        TrafficControlHelper tch;
        tch.SetRootQueueDisc("ns3::RedQueueDisc",
                             "MaxSize",
                             QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, queueSize)),
                             "MinTh",
                             DoubleValue(minTh),
                             "MaxTh",
                             DoubleValue(maxTh),
                             "QW",
                             DoubleValue(qW),
                             "LInterm",
                             DoubleValue(lInterm),
                             "MeanPktSize",
                             UintegerValue(1000),
                             "Gentle",
                             BooleanValue(true),
                             "AdaptMaxP",
                             BooleanValue(true),
                             "Alpha",
                             DoubleValue(0.01),
                             "Beta",
                             DoubleValue(0.9),
                             "Interval",
                             TimeValue(Seconds(0.5)),
                             "LinkBandwidth",
                             DataRateValue(DataRate(bottleneckRate)),
                             "LinkDelay",
                             TimeValue(Time(delay)));
        coreFwdQds = tch.Install(coreDevs.Get(0));
    }
    else if (aqm == "droptail")
    {
        coreFwdQds = tchFifo.Install(coreDevs.Get(0));
    }
    else
    {
        NS_ABORT_MSG("Unknown AQM: " << aqm);
    }

    tchFifo.Install(coreDevs.Get(1));
    addr.Assign(coreDevs);
    addr.NewNetwork();

    Ptr<QueueDisc> qd = coreFwdQds.Get(0);
    Ptr<KredQueueDisc> kredQd = qd->GetObject<KredQueueDisc>();
    if (kredQd)
    {
        kredQd->AssignStreams(100);
    }
    else
    {
        Ptr<RedQueueDisc> redQd = qd->GetObject<RedQueueDisc>();
        if (redQd)
        {
            redQd->AssignStreams(100);
        }
    }

    Ptr<UniformRandomVariable> accessDelayRng = CreateObject<UniformRandomVariable>();
    accessDelayRng->SetStream(200);

    const uint16_t basePort = 6000;
    SimCollector collector;
    collector.qd = qd;
    collector.kredQd = kredQd;
    collector.warmup = warmup;
    collector.duration = duration;
    collector.sampleInterval = sampleInterval;

    for (uint32_t i = 0; i < totalFlows; ++i)
    {
        double accessDelayMs = 1.0;
        if (scenario == "step-rttvar")
        {
            accessDelayMs = accessDelayRng->GetValue(1.0, 20.0);
        }

        PointToPointHelper accessP2p;
        accessP2p.SetDeviceAttribute("DataRate", StringValue(accessRate));
        accessP2p.SetChannelAttribute("Delay", TimeValue(MilliSeconds(accessDelayMs)));
        accessP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));

        NetDeviceContainer srcDev = accessP2p.Install(sources.Get(i), core.Get(0));
        tchFifo.Install(srcDev);
        addr.Assign(srcDev);
        addr.NewNetwork();

        PointToPointHelper dstP2p;
        dstP2p.SetDeviceAttribute("DataRate", StringValue(accessRate));
        dstP2p.SetChannelAttribute("Delay", StringValue("1ms"));
        dstP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));
        NetDeviceContainer dstDev = dstP2p.Install(core.Get(1), sinks.Get(i));
        tchFifo.Install(dstDev);
        Ipv4InterfaceContainer dstIf = addr.Assign(dstDev);
        addr.NewNetwork();

        PacketSinkHelper sinkHelper("ns3::TcpSocketFactory",
                                    InetSocketAddress(Ipv4Address::GetAny(), basePort + i));
        ApplicationContainer sinkApp = sinkHelper.Install(sinks.Get(i));
        sinkApp.Start(Seconds(0.0));
        sinkApp.Stop(Seconds(duration + 0.5));
        collector.sinks.push_back(DynamicCast<PacketSink>(sinkApp.Get(0)));

        auto makeSrc = [&](double startS, double stopS) {
            BulkSendHelper srcHelper("ns3::TcpSocketFactory",
                                     InetSocketAddress(dstIf.GetAddress(1), basePort + i));
            srcHelper.SetAttribute("MaxBytes", UintegerValue(0));
            srcHelper.SetAttribute("SendSize", UintegerValue(960));
            ApplicationContainer app = srcHelper.Install(sources.Get(i));
            ScheduleWindow(app.Get(0), startS, stopS, duration);
        };

        if (scenario == "grad")
        {
            // Paper Fig. 4a: 50 flows [0,50)s, linear ramp 50->250 over [50,250)s, hold to 300s
            double startS = 0.0;
            if (i >= 50)
            {
                startS = 50.0 + static_cast<double>(i - 50);
            }
            makeSrc(startS, duration);
        }
        else
        {
            // Paper Fig. 4b / kred-ns2/kred.tcl: 50/25/100/50/25/100 every 50 s
            if (i < 25)
            {
                makeSrc(0.0, duration);
            }
            else if (i < 50)
            {
                makeSrc(0.0, 50.0);
                makeSrc(100.0, 200.0);
                makeSrc(250.0, duration);
            }
            else
            {
                makeSrc(100.0, 150.0);
                makeSrc(250.0, duration);
            }
        }
    }

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    qd->TraceConnectWithoutContext("SojournTime",
                                   MakeCallback(&SimCollector::OnSojourn, &collector));
    if (kredQd)
    {
        kredQd->TraceConnectWithoutContext("AverageQueueLength",
                                           MakeCallback(&SimCollector::OnAvgQTrace, &collector));
        kredQd->TraceConnectWithoutContext("CurMaxP",
                                           MakeCallback(&SimCollector::OnMaxPTrace, &collector));
    }

    if (!traceCsv.empty())
    {
        collector.traceOut.open(traceCsv);
        if (collector.traceOut.is_open())
        {
            collector.traceOut << "time_s,cur_q_pkts,avg_q_pkts,cur_max_p\n";
        }
    }

    Simulator::Schedule(Seconds(warmup), &SimCollector::RecordWarmup, &collector);
    Simulator::Schedule(Seconds(sampleInterval), &SimCollector::Sample, &collector);
    Simulator::Schedule(Seconds(duration), &SimCollector::RecordEnd, &collector);

    Simulator::Stop(Seconds(duration + 0.5));
    Simulator::Run();

    if (collector.traceOut.is_open())
    {
        collector.traceOut.close();
    }

    const StatsSnapshot base = collector.hasWarmupSnap ? collector.warmupSnap : StatsSnapshot{};
    const StatsSnapshot end = collector.endSnap;
    const double winSec = std::max(1e-9, duration - warmup);

    const uint64_t rxWin = end.rxPkts - base.rxPkts;
    const uint64_t drpWin = end.dropPkts - base.dropPkts;
    const uint64_t deqBytesWin = end.deqBytes - base.deqBytes;
    const double dropPct =
        (rxWin > 0) ? (100.0 * static_cast<double>(drpWin) / static_cast<double>(rxWin)) : 0.0;
    const double linkMbps = (static_cast<double>(deqBytesWin) * 8.0) / (winSec * 1e6);

    std::vector<double> flowRates;
    flowRates.reserve(totalFlows);
    double goodputBytesWin = 0.0;
    for (uint32_t i = 0; i < totalFlows; ++i)
    {
        const uint64_t baseRx = (i < base.sinkRxBytes.size()) ? base.sinkRxBytes[i] : 0;
        const uint64_t endRx = (i < end.sinkRxBytes.size()) ? end.sinkRxBytes[i] : 0;
        const double b = static_cast<double>(endRx - baseRx);
        goodputBytesWin += b;
        flowRates.push_back((b * 8.0) / (winSec * 1e6));
    }
    const double goodputMbps = (goodputBytesWin * 8.0) / (winSec * 1e6);
    const double jain = ComputeJainIndex(flowRates);

    const SummaryStats qStats = ComputeSummary(collector.curQSamples);
    const SummaryStats dStats = ComputeSummary(collector.delayMsSamples);

    const bool somActive = kredQd ? kredQd->IsSomActive() : false;

    std::cout << std::fixed << std::setprecision(4)
              << "aqm=" << aqm << " scenario=" << scenario << " delay=" << delay
              << " seed=" << seed << " run=" << run << " som_active=" << (somActive ? 1 : 0)
              << " q_mean=" << qStats.mean << " q_std=" << qStats.stdDev
              << " q_cv=" << qStats.cv << " q_oor_pct=" << qStats.outOfRangePct
              << " delay_mean_ms=" << dStats.mean << " delay_std_ms=" << dStats.stdDev
              << " drop_pct=" << dropPct << " link_mbps=" << linkMbps
              << " goodput_mbps=" << goodputMbps << " jain=" << jain << std::endl;

    if (!summaryCsv.empty())
    {
        bool writeHeader = false;
        {
            std::ifstream check(summaryCsv);
            writeHeader = !check.good() || check.peek() == std::ifstream::traits_type::eof();
        }
        std::ofstream ofs(summaryCsv, std::ios::out | std::ios::app);
        if (ofs.is_open())
        {
            if (writeHeader)
            {
                ofs << "aqm,scenario,delay,seed,run,duration,warmup,min_th,max_th,q_w,som_rows,"
                       "som_cols,som_active,q_mean,q_std,q_cv,q_oor_pct,delay_mean_ms,"
                       "delay_std_ms,drop_pct,link_mbps,goodput_mbps,jain,rx_pkts,drop_pkts\n";
            }
            ofs << std::fixed << std::setprecision(6) << aqm << ',' << scenario << ',' << delay
                << ',' << seed << ',' << run << ',' << duration << ',' << warmup << ',' << minTh
                << ',' << maxTh << ',' << qW << ',' << somRows << ',' << somCols << ','
                << (somActive ? 1 : 0) << ',' << qStats.mean << ',' << qStats.stdDev << ','
                << qStats.cv << ',' << qStats.outOfRangePct << ',' << dStats.mean << ','
                << dStats.stdDev << ',' << dropPct << ',' << linkMbps << ',' << goodputMbps << ','
                << jain << ',' << rxWin << ',' << drpWin << '\n';
        }
    }

    Simulator::Destroy();
    return 0;
}
