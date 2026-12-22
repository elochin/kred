/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Offline training scenario for Kohonen-RED (KRED), equivalent to train.tcl.
 * Produces a versioned KRED_SOM_V1 weight file to be loaded by kred-sim.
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
#include <string>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("KredTrain");

namespace
{

struct TrainTraceWriter
{
    std::ofstream out;
    Ptr<KredQueueDisc> qd;
    double interval{0.5};
    double stopTime{600.0};

    void Sample()
    {
        if (out.is_open() && qd)
        {
            out << std::fixed << std::setprecision(4) << Simulator::Now().GetSeconds() << ','
                << qd->GetInternalQueue(0)->GetNPackets() << ',' << qd->GetQAvg() << ','
                << qd->GetCurMaxP() << ',' << qd->GetTrainCount() << ','
                << (qd->IsTrainingFinished() ? 1 : 0) << '\n';
        }
        if (Simulator::Now().GetSeconds() + interval <= stopTime + 1e-9)
        {
            Simulator::Schedule(Seconds(interval), &TrainTraceWriter::Sample, this);
        }
    }
};

} // namespace

int
main(int argc, char* argv[])
{
    bool legacy = false;
    uint32_t nFlows = 20;
    double duration = 600.0;
    std::string bottleneckRate = "5Mbps";
    std::string accessRate = "10Mbps";
    std::string delay = "50ms";
    uint32_t queueSize = 200;
    double minTh = 100.0;
    double maxTh = 150.0;
    double qW = 0.00008;
    double lInterm = 10.0;
    int64_t trainSteps = 40000;
    uint32_t somRows = 25;
    uint32_t somCols = 25;
    double exploreSigma = 0.05;
    uint32_t earlyStopWindow = 0;
    double earlyStopTol = 0.02;
    uint32_t seed = 1;
    uint32_t run = 1;
    double sampleInterval = 0.5;
    std::string weightFile = "kred-weights.txt";
    std::string traceCsv = "";

    CommandLine cmd(__FILE__);
    cmd.AddValue("legacy", "Use Legacy=true mode reproducing ns-2 kred.cc flaws", legacy);
    cmd.AddValue("nFlows", "Number of long-lived TCP NewReno flows", nFlows);
    cmd.AddValue("duration", "Training duration in seconds", duration);
    cmd.AddValue("bottleneckRate", "Core bottleneck link rate", bottleneckRate);
    cmd.AddValue("accessRate", "Access link rate", accessRate);
    cmd.AddValue("delay", "One-way core link delay", delay);
    cmd.AddValue("queueSize", "Core bottleneck queue limit in packets", queueSize);
    cmd.AddValue("minTh", "KRED minimum threshold in packets", minTh);
    cmd.AddValue("maxTh", "KRED maximum threshold in packets", maxTh);
    cmd.AddValue("qW", "RED EWMA weight", qW);
    cmd.AddValue("lInterm", "Inverse of initial max_p", lInterm);
    cmd.AddValue("trainSteps", "Number of SOM training steps", trainSteps);
    cmd.AddValue("somRows", "SOM grid rows", somRows);
    cmd.AddValue("somCols", "SOM grid columns", somCols);
    cmd.AddValue("exploreSigma", "Exploration Gaussian std dev (non-legacy)", exploreSigma);
    cmd.AddValue("earlyStopWindow", "Optional early-stop window (0 disables)", earlyStopWindow);
    cmd.AddValue("earlyStopTol", "Early-stop max relative error tolerance", earlyStopTol);
    cmd.AddValue("seed", "ns-3 RNG seed", seed);
    cmd.AddValue("run", "ns-3 RNG run number", run);
    cmd.AddValue("sampleInterval", "CSV trace sampling interval in seconds", sampleInterval);
    cmd.AddValue("weightFile", "Output KRED_SOM_V1 weight file", weightFile);
    cmd.AddValue("traceCsv", "Optional CSV trace output path", traceCsv);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    // TCP NewReno with ~1000 B wire packets (960 B payload + 40 B TCP/IP) and large window
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", StringValue("ns3::TcpNewReno"));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(960));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(10485760));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(10485760));
    Config::SetDefault("ns3::TcpSocket::InitialCwnd", UintegerValue(2));
    Config::SetDefault("ns3::TcpSocketBase::UseEcn", StringValue("Off"));

    NodeContainer sources;
    sources.Create(nFlows);
    NodeContainer sinks;
    sinks.Create(nFlows);
    NodeContainer core;
    core.Create(2);

    InternetStackHelper stack;
    stack.Install(sources);
    stack.Install(sinks);
    stack.Install(core);

    Ipv4AddressHelper addr;
    addr.SetBase("10.0.0.0", "255.255.255.252");

    // Core link with KRED on forward direction (core0 -> core1)
    PointToPointHelper coreP2p;
    coreP2p.SetDeviceAttribute("DataRate", StringValue(bottleneckRate));
    coreP2p.SetChannelAttribute("Delay", StringValue(delay));
    coreP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));
    NetDeviceContainer coreDevs = coreP2p.Install(core);

    TrafficControlHelper tchKred;
    tchKred.SetRootQueueDisc("ns3::KredQueueDisc",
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
                             BooleanValue(legacy),
                             "SomRows",
                             UintegerValue(somRows),
                             "SomCols",
                             UintegerValue(somCols),
                             "TrainSteps",
                             IntegerValue(trainSteps),
                             "Interval",
                             TimeValue(Seconds(0.0)),
                             "ExploreSigma",
                             DoubleValue(exploreSigma),
                             "EarlyStopWindow",
                             UintegerValue(earlyStopWindow),
                             "EarlyStopTolerance",
                             DoubleValue(earlyStopTol),
                             "SaveWeightFile",
                             StringValue(weightFile));
    QueueDiscContainer coreFwdQds = tchKred.Install(coreDevs.Get(0));
    Ptr<KredQueueDisc> kredQd = coreFwdQds.Get(0)->GetObject<KredQueueDisc>();
    kredQd->AssignStreams(100);

    TrafficControlHelper tchFifo;
    tchFifo.SetRootQueueDisc("ns3::FifoQueueDisc",
                             "MaxSize",
                             QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, queueSize)));
    tchFifo.Install(coreDevs.Get(1));
    addr.Assign(coreDevs);
    addr.NewNetwork();

    PointToPointHelper accessP2p;
    accessP2p.SetDeviceAttribute("DataRate", StringValue(accessRate));
    accessP2p.SetChannelAttribute("Delay", StringValue("1ms"));
    accessP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));

    const uint16_t basePort = 5000;
    for (uint32_t i = 0; i < nFlows; ++i)
    {
        NetDeviceContainer srcDev = accessP2p.Install(sources.Get(i), core.Get(0));
        tchFifo.Install(srcDev);
        addr.Assign(srcDev);
        addr.NewNetwork();

        NetDeviceContainer dstDev = accessP2p.Install(core.Get(1), sinks.Get(i));
        tchFifo.Install(dstDev);
        Ipv4InterfaceContainer dstIf = addr.Assign(dstDev);
        addr.NewNetwork();

        PacketSinkHelper sinkHelper("ns3::TcpSocketFactory",
                                    InetSocketAddress(Ipv4Address::GetAny(), basePort + i));
        ApplicationContainer sinkApp = sinkHelper.Install(sinks.Get(i));
        sinkApp.Start(Seconds(0.0));
        sinkApp.Stop(Seconds(duration + 1.0));

        BulkSendHelper srcHelper("ns3::TcpSocketFactory",
                                 InetSocketAddress(dstIf.GetAddress(1), basePort + i));
        srcHelper.SetAttribute("MaxBytes", UintegerValue(0));
        srcHelper.SetAttribute("SendSize", UintegerValue(960));
        ApplicationContainer srcApp = srcHelper.Install(sources.Get(i));
        srcApp.Start(Seconds(0.0));
        srcApp.Stop(Seconds(duration));
    }

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    TrainTraceWriter tracer;
    tracer.qd = kredQd;
    tracer.interval = sampleInterval;
    tracer.stopTime = duration;
    if (!traceCsv.empty())
    {
        tracer.out.open(traceCsv);
        if (tracer.out.is_open())
        {
            tracer.out << "time_s,cur_q_pkts,avg_q_pkts,cur_max_p,train_count,finished\n";
            Simulator::Schedule(Seconds(sampleInterval), &TrainTraceWriter::Sample, &tracer);
        }
    }

    Simulator::Stop(Seconds(duration + 1.0));
    Simulator::Run();

    // Always write the final trained weight file (even if TrainSteps wasn't fully reached)
    std::string saveErr;
    const bool saved = kredQd->SaveSomWeights(weightFile, &saveErr);
    if (!saved)
    {
        std::cerr << "ERROR saving weights: " << saveErr << std::endl;
    }

    const QueueDisc::Stats st = kredQd->GetStats();
    const uint64_t totalRx = st.nTotalReceivedPackets;
    const uint64_t totalDrp = st.nTotalDroppedPackets;
    const double dropPct =
        (totalRx > 0) ? (100.0 * static_cast<double>(totalDrp) / static_cast<double>(totalRx)) : 0.0;

    std::cout << "kred-train done"
              << " legacy=" << (legacy ? 1 : 0)
              << " seed=" << seed
              << " run=" << run
              << " flows=" << nFlows
              << " duration=" << duration
              << " train_count=" << kredQd->GetTrainCount()
              << " finished=" << (kredQd->IsTrainingFinished() ? 1 : 0)
              << " final_q_avg=" << std::fixed << std::setprecision(3) << kredQd->GetQAvg()
              << " final_max_p=" << std::setprecision(5) << kredQd->GetCurMaxP()
              << " rx_pkts=" << totalRx
              << " drop_pkts=" << totalDrp
              << " drop_pct=" << std::setprecision(2) << dropPct
              << " weights=" << weightFile
              << " saved=" << (saved ? 1 : 0) << std::endl;

    if (tracer.out.is_open())
    {
        tracer.out.close();
    }
    Simulator::Destroy();
    return saved ? 0 : 1;
}
