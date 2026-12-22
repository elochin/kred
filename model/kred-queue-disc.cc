/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "kred-queue-disc.h"

#include "ns3/abort.h"
#include "ns3/double.h"
#include "ns3/drop-tail-queue.h"
#include "ns3/log.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/string.h"
#include "ns3/uinteger.h"

#include <algorithm>
#include <cmath>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("KredQueueDisc");

NS_OBJECT_ENSURE_REGISTERED(KredQueueDisc);

TypeId
KredQueueDisc::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::KredQueueDisc")
            .SetParent<QueueDisc>()
            .SetGroupName("TrafficControl")
            .AddConstructor<KredQueueDisc>()
            .AddAttribute("MeanPktSize",
                          "Average packet size in bytes",
                          UintegerValue(1000),
                          MakeUintegerAccessor(&KredQueueDisc::m_meanPktSize),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("IdlePktSize",
                          "Average packet size used during idle times (0 uses MeanPktSize)",
                          UintegerValue(0),
                          MakeUintegerAccessor(&KredQueueDisc::m_idlePktSize),
                          MakeUintegerChecker<uint32_t>())
            .AddAttribute("Wait",
                          "True for waiting between dropped packets",
                          BooleanValue(true),
                          MakeBooleanAccessor(&KredQueueDisc::m_isWait),
                          MakeBooleanChecker())
            .AddAttribute("Gentle",
                          "True to increase dropping probability slowly above MaxTh",
                          BooleanValue(true),
                          MakeBooleanAccessor(&KredQueueDisc::m_isGentle),
                          MakeBooleanChecker())
            .AddAttribute("MinTh",
                          "Minimum average queue length threshold (packets or bytes)",
                          DoubleValue(100.0),
                          MakeDoubleAccessor(&KredQueueDisc::m_minTh),
                          MakeDoubleChecker<double>(0.0))
            .AddAttribute("MaxTh",
                          "Maximum average queue length threshold (packets or bytes)",
                          DoubleValue(150.0),
                          MakeDoubleAccessor(&KredQueueDisc::m_maxTh),
                          MakeDoubleChecker<double>(0.0))
            .AddAttribute("MaxSize",
                          "The maximum queue size accepted by this queue disc",
                          QueueSizeValue(QueueSize("200p")),
                          MakeQueueSizeAccessor(&QueueDisc::SetMaxSize, &QueueDisc::GetMaxSize),
                          MakeQueueSizeChecker())
            .AddAttribute("QW",
                          "EWMA queue weight (0 auto-computes from LinkBandwidth)",
                          DoubleValue(0.00008),
                          MakeDoubleAccessor(&KredQueueDisc::m_qW),
                          MakeDoubleChecker<double>(0.0, 1.0))
            .AddAttribute("LInterm",
                          "Inverse of initial max_p (initial CurMaxP = 1 / LInterm)",
                          DoubleValue(10.0),
                          MakeDoubleAccessor(&KredQueueDisc::m_lInterm),
                          MakeDoubleChecker<double>(1e-9))
            .AddAttribute("Ns1Compat",
                          "If true, do not reset drop count on forced drops (ns-1 behavior)",
                          BooleanValue(false),
                          MakeBooleanAccessor(&KredQueueDisc::m_isNs1Compat),
                          MakeBooleanChecker())
            .AddAttribute("LinkBandwidth",
                          "The bottleneck link bandwidth",
                          DataRateValue(DataRate("5Mbps")),
                          MakeDataRateAccessor(&KredQueueDisc::m_linkBandwidth),
                          MakeDataRateChecker())
            .AddAttribute("LinkDelay",
                          "The bottleneck link one-way delay",
                          TimeValue(MilliSeconds(30)),
                          MakeTimeAccessor(&KredQueueDisc::m_linkDelay),
                          MakeTimeChecker())
            .AddAttribute("UseEcn",
                          "True to mark ECN-capable packets instead of dropping",
                          BooleanValue(false),
                          MakeBooleanAccessor(&KredQueueDisc::m_useEcn),
                          MakeBooleanChecker())
            .AddAttribute("UseHardDrop",
                          "True to always drop packets above hard threshold",
                          BooleanValue(true),
                          MakeBooleanAccessor(&KredQueueDisc::m_useHardDrop),
                          MakeBooleanChecker())
            .AddAttribute("Legacy",
                          "If true, reproduce algorithmic flaws of ns-2 kred.cc (see doc/kred.md)",
                          BooleanValue(false),
                          MakeBooleanAccessor(&KredQueueDisc::m_legacy),
                          MakeBooleanChecker())
            .AddAttribute("SomRows",
                          "Number of rows in the 2D Kohonen grid",
                          UintegerValue(25),
                          MakeUintegerAccessor(&KredQueueDisc::m_somRows),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("SomCols",
                          "Number of columns in the 2D Kohonen grid",
                          UintegerValue(25),
                          MakeUintegerAccessor(&KredQueueDisc::m_somCols),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("TrainSteps",
                          ">0 trains SOM for N steps; <0 loads WeightFile for inference; 0 disables "
                          "SOM",
                          IntegerValue(-1),
                          MakeIntegerAccessor(&KredQueueDisc::m_trainSteps),
                          MakeIntegerChecker<int64_t>())
            .AddAttribute("Interval",
                          "Minimum time interval between SOM updates",
                          TimeValue(Seconds(0)),
                          MakeTimeAccessor(&KredQueueDisc::m_interval),
                          MakeTimeChecker())
            .AddAttribute("CurQLenMethod",
                          "0: feed EWMA queue length to SOM; 1: feed instantaneous queue length",
                          UintegerValue(0),
                          MakeUintegerAccessor(&KredQueueDisc::m_curQLenMethod),
                          MakeUintegerChecker<uint32_t>(0, 1))
            .AddAttribute("WeightFile",
                          "Path to SOM weight file to load in inference mode (TrainSteps < 0)",
                          StringValue(""),
                          MakeStringAccessor(&KredQueueDisc::m_weightFile),
                          MakeStringChecker())
            .AddAttribute("SaveWeightFile",
                          "Optional path to save trained SOM weights when training finishes",
                          StringValue(""),
                          MakeStringAccessor(&KredQueueDisc::m_saveWeightFile),
                          MakeStringChecker())
            .AddAttribute("ExploreSigma",
                          "Exploration Gaussian std dev in non-legacy training mode",
                          DoubleValue(0.05),
                          MakeDoubleAccessor(&KredQueueDisc::m_exploreSigma),
                          MakeDoubleChecker<double>(0.0))
            .AddAttribute("TargetQueue",
                          "Target queue length for non-legacy score (<0 uses 0.5*(MinTh+MaxTh))",
                          DoubleValue(-1.0),
                          MakeDoubleAccessor(&KredQueueDisc::m_targetQueue),
                          MakeDoubleChecker<double>())
            .AddAttribute("EarlyStopWindow",
                          "Samples window for optional non-legacy early stopping (0 disables)",
                          UintegerValue(0),
                          MakeUintegerAccessor(&KredQueueDisc::m_earlyStopWindow),
                          MakeUintegerChecker<uint32_t>())
            .AddAttribute("EarlyStopTolerance",
                          "Max relative deviation from target over EarlyStopWindow to stop",
                          DoubleValue(0.02),
                          MakeDoubleAccessor(&KredQueueDisc::m_earlyStopTolerance),
                          MakeDoubleChecker<double>(0.0))
            .AddTraceSource("CurrentQueueLength",
                            "Instantaneous queue length at arrival",
                            MakeTraceSourceAccessor(&KredQueueDisc::m_traceCurQLen),
                            "ns3::TracedValueCallback::Uint32")
            .AddTraceSource("AverageQueueLength",
                            "EWMA queue length",
                            MakeTraceSourceAccessor(&KredQueueDisc::m_traceAvgQLen),
                            "ns3::TracedValueCallback::Double")
            .AddTraceSource("DropProbability",
                            "Effective drop probability p_a after ModifyP",
                            MakeTraceSourceAccessor(&KredQueueDisc::m_traceDropProb),
                            "ns3::TracedValueCallback::Double")
            .AddTraceSource("CurMaxP",
                            "Current RED max_p value controlled by SOM",
                            MakeTraceSourceAccessor(&KredQueueDisc::m_traceCurMaxP),
                            "ns3::TracedValueCallback::Double")
            .AddTraceSource("SomWinner",
                            "Winning neuron index (BMU) in the Kohonen layer",
                            MakeTraceSourceAccessor(&KredQueueDisc::m_traceSomWinner),
                            "ns3::TracedValueCallback::Uint32")
            .AddTraceSource("DropReason",
                            "Reason string emitted whenever KRED drops or marks a packet",
                            MakeTraceSourceAccessor(&KredQueueDisc::m_traceDropReason),
                            "ns3::KredQueueDisc::DropReasonCallback");

    return tid;
}

KredQueueDisc::KredQueueDisc()
    : QueueDisc(QueueDiscSizePolicy::SINGLE_INTERNAL_QUEUE),
      m_meanPktSize(1000),
      m_idlePktSize(0),
      m_isWait(true),
      m_isGentle(true),
      m_minTh(100.0),
      m_maxTh(150.0),
      m_qW(0.00008),
      m_lInterm(10.0),
      m_isNs1Compat(false),
      m_linkBandwidth(DataRate("5Mbps")),
      m_linkDelay(MilliSeconds(30)),
      m_useEcn(false),
      m_useHardDrop(true),
      m_legacy(false),
      m_somRows(25),
      m_somCols(25),
      m_trainSteps(-1),
      m_interval(Seconds(0)),
      m_curQLenMethod(0),
      m_exploreSigma(0.05),
      m_targetQueue(-1.0),
      m_earlyStopWindow(0),
      m_earlyStopTolerance(0.02),
      m_vA(0.0),
      m_vB(0.0),
      m_vC(0.0),
      m_vD(0.0),
      m_ptc(0.0),
      m_qAvg(0.0),
      m_curMaxP(0.1),
      m_vProb(0.0),
      m_count(0),
      m_countBytes(0),
      m_old(0),
      m_idle(1),
      m_idleTime(NanoSeconds(0)),
      m_lastSet(Seconds(0)),
      m_status(Between),
      m_som(25, 25, 2, 1),
      m_trainPhase(Init1),
      m_trainCount(0),
      m_somActive(false),
      m_trainingFinished(false),
      m_weightsSaved(false),
      m_hasPrevUpdate(false),
      m_prevQLen(0.0),
      m_lastWinner(0),
      m_lastInput0(0.0),
      m_lastInput1(0.0),
      m_traceCurQLen(0),
      m_traceAvgQLen(0.0),
      m_traceDropProb(0.0),
      m_traceCurMaxP(0.1),
      m_traceSomWinner(0)
{
    NS_LOG_FUNCTION(this);
    m_uv = CreateObject<UniformRandomVariable>();
    m_nv = CreateObject<NormalRandomVariable>();
}

KredQueueDisc::~KredQueueDisc()
{
    NS_LOG_FUNCTION(this);
}

void
KredQueueDisc::DoDispose()
{
    NS_LOG_FUNCTION(this);
    if (m_somActive && m_trainSteps > 0 && !m_saveWeightFile.empty() && !m_weightsSaved)
    {
        std::string err;
        if (SaveSomWeights(m_saveWeightFile, &err))
        {
            m_weightsSaved = true;
        }
        else
        {
            NS_LOG_WARN("Failed to save SOM weights on dispose: " << err);
        }
    }
    m_uv = nullptr;
    m_nv = nullptr;
    m_recentAve.clear();
    QueueDisc::DoDispose();
}

void
KredQueueDisc::SetTh(double minTh, double maxTh)
{
    NS_LOG_FUNCTION(this << minTh << maxTh);
    NS_ASSERT(minTh <= maxTh);
    m_minTh = minTh;
    m_maxTh = maxTh;
}

int64_t
KredQueueDisc::AssignStreams(int64_t stream)
{
    NS_LOG_FUNCTION(this << stream);
    m_uv->SetStream(stream);
    m_nv->SetStream(stream + 1);
    return 2;
}

double
KredQueueDisc::GetQAvg() const
{
    return m_qAvg;
}

double
KredQueueDisc::GetCurMaxP() const
{
    return m_curMaxP;
}

double
KredQueueDisc::GetDropProb() const
{
    return m_vProb;
}

int64_t
KredQueueDisc::GetTrainCount() const
{
    return m_trainCount;
}

bool
KredQueueDisc::IsTrainingFinished() const
{
    return m_trainingFinished;
}

bool
KredQueueDisc::IsSomActive() const
{
    return m_somActive;
}

bool
KredQueueDisc::IsLegacy() const
{
    return m_legacy;
}

const kred::SomMap&
KredQueueDisc::GetSomMap() const
{
    return m_som;
}

bool
KredQueueDisc::SaveSomWeights(const std::string& path, std::string* errMsg) const
{
    kred::SomMetadata meta;
    meta.rows = m_som.GetRows();
    meta.cols = m_som.GetCols();
    meta.inputDim = m_som.GetInputDim();
    meta.outputDim = m_som.GetOutputDim();
    meta.seed = RngSeedManager::GetSeed();
    meta.run = static_cast<uint32_t>(RngSeedManager::GetRun());
    meta.legacy = m_legacy;
    meta.minTh = m_minTh;
    meta.maxTh = m_maxTh;
    meta.trainSteps = m_trainCount;
    return m_som.SaveToFile(path, meta, errMsg);
}

bool
KredQueueDisc::CheckConfig()
{
    NS_LOG_FUNCTION(this);
    if (GetNQueueDiscClasses() > 0)
    {
        NS_LOG_ERROR("KredQueueDisc cannot have classes");
        return false;
    }
    if (GetNPacketFilters() > 0)
    {
        NS_LOG_ERROR("KredQueueDisc cannot have packet filters");
        return false;
    }
    if (GetNInternalQueues() == 0)
    {
        AddInternalQueue(
            CreateObjectWithAttributes<DropTailQueue<QueueDiscItem>>("MaxSize",
                                                                     QueueSizeValue(GetMaxSize())));
    }
    if (GetNInternalQueues() != 1)
    {
        NS_LOG_ERROR("KredQueueDisc needs 1 internal queue");
        return false;
    }
    if (m_minTh > m_maxTh)
    {
        NS_LOG_ERROR("MinTh must be <= MaxTh");
        return false;
    }
    if (m_somRows == 0 || m_somCols == 0)
    {
        NS_LOG_ERROR("SomRows and SomCols must be >= 1");
        return false;
    }
    if (m_lInterm <= 0.0)
    {
        NS_LOG_ERROR("LInterm must be > 0");
        return false;
    }
    return true;
}

void
KredQueueDisc::InitializeParams()
{
    NS_LOG_FUNCTION(this);

    m_ptc = static_cast<double>(m_linkBandwidth.GetBitRate()) / (8.0 * m_meanPktSize);
    if (m_qW == 0.0 && m_ptc > 0.0)
    {
        m_qW = 1.0 - std::exp(-1.0 / m_ptc);
    }

    const double thDiff = (m_maxTh == m_minTh) ? 1.0 : (m_maxTh - m_minTh);
    m_vA = 1.0 / thDiff;
    m_vB = -m_minTh / thDiff;
    m_curMaxP = 1.0 / m_lInterm;
    UpdateGentleParams();

    m_qAvg = 0.0;
    m_vProb = 0.0;
    m_count = 0;
    m_countBytes = 0;
    m_old = 0;
    m_idle = 1;
    m_idleTime = NanoSeconds(0);
    m_lastSet = Seconds(0);
    m_status = Between;
    m_trainPhase = Init1;
    m_trainCount = 0;
    m_trainingFinished = false;
    m_weightsSaved = false;
    m_hasPrevUpdate = false;
    m_prevQLen = 0.0;
    m_lastWinner = 0;
    m_lastInput0 = 0.0;
    m_lastInput1 = 0.0;
    m_recentAve.clear();

    m_som = kred::SomMap(m_somRows, m_somCols, 2, 1);

    if (m_trainSteps > 0)
    {
        // Training mode
        auto rngFn = [this](double lo, double hi) { return m_uv->GetValue(lo, hi); };
        if (m_legacy)
        {
            // A-08: legacy ns-2 initialized weights in [-30, 30] and output weights to 0.0
            m_som.InitializeWeights(-30.0, 30.0, 0.0, rngFn);
        }
        else
        {
            m_som.InitializeWeights(m_minTh, m_maxTh, m_curMaxP, rngFn);
        }
        m_somActive = true;
    }
    else if (m_trainSteps < 0)
    {
        // Inference mode: load in InitializeParams() (fixes A-15), graceful fallback (fixes A-04)
        if (m_weightFile.empty())
        {
            NS_LOG_WARN("KredQueueDisc inference mode with empty WeightFile; falling back to RED "
                        "with CurMaxP="
                        << m_curMaxP);
            m_somActive = false;
        }
        else
        {
            kred::SomMetadata meta;
            std::string err;
            if (m_som.LoadFromFile(m_weightFile, &meta, &err))
            {
                m_somActive = true;
                NS_LOG_INFO("Loaded SOM weights from " << m_weightFile << " (" << meta.rows << "x"
                                                       << meta.cols << ")");
            }
            else
            {
                NS_LOG_WARN("Failed to load SOM weights (" << err
                                                           << "); falling back to RED with CurMaxP="
                                                           << m_curMaxP);
                m_somActive = false;
            }
        }
    }
    else
    {
        // TrainSteps == 0: SOM disabled (pure RED baseline)
        m_somActive = false;
    }

    m_traceCurMaxP = m_curMaxP;
    m_traceAvgQLen = m_qAvg;
    m_traceDropProb = m_vProb;
}

void
KredQueueDisc::UpdateGentleParams()
{
    if (m_isGentle && m_maxTh > 0.0)
    {
        m_vC = (1.0 - m_curMaxP) / m_maxTh;
        m_vD = 2.0 * m_curMaxP - 1.0;
    }
}

bool
KredQueueDisc::DoEnqueue(Ptr<QueueDiscItem> item)
{
    NS_LOG_FUNCTION(this << item);

    const uint32_t nQueued = GetInternalQueue(0)->GetCurrentSize().GetValue();
    uint32_t m = 0;

    if (m_idle == 1)
    {
        const Time now = Simulator::Now();
        if (m_idlePktSize > 0)
        {
            const double ptc = m_ptc * static_cast<double>(m_meanPktSize) / m_idlePktSize;
            m = static_cast<uint32_t>(std::max(0.0, ptc * (now - m_idleTime).GetSeconds()));
        }
        else
        {
            m = static_cast<uint32_t>(std::max(0.0, m_ptc * (now - m_idleTime).GetSeconds()));
        }
        m_idle = 0;
    }

    m_qAvg = Estimator(nQueued, m + 1, m_qAvg, m_qW);
    m_traceCurQLen = nQueued;
    m_traceAvgQLen = m_qAvg;

    m_count++;
    m_countBytes += item->GetSize();

    DropType dropType = DTYPE_NONE;
    if (m_qAvg >= m_minTh && nQueued > 1)
    {
        if ((!m_isGentle && m_qAvg >= m_maxTh) || (m_isGentle && m_qAvg >= 2.0 * m_maxTh))
        {
            dropType = DTYPE_FORCED;
        }
        else if (m_old == 0)
        {
            m_count = 1;
            m_countBytes = item->GetSize();
            m_old = 1;
        }
        else if (DropEarly(item, nQueued))
        {
            dropType = DTYPE_UNFORCED;
        }
    }
    else
    {
        m_vProb = 0.0;
        m_old = 0;
    }

    m_traceDropProb = m_vProb;

    if (dropType == DTYPE_UNFORCED)
    {
        if (!m_useEcn || !Mark(item, UNFORCED_MARK))
        {
            m_traceDropReason(std::string(UNFORCED_DROP));
            DropBeforeEnqueue(item, UNFORCED_DROP);
            return false;
        }
        m_traceDropReason(std::string(UNFORCED_MARK));
    }
    else if (dropType == DTYPE_FORCED)
    {
        if (m_useHardDrop || !m_useEcn || !Mark(item, FORCED_MARK))
        {
            m_traceDropReason(std::string(FORCED_DROP));
            DropBeforeEnqueue(item, FORCED_DROP);
            // Aligned with ns-2 kred.cc:251 (reset drop counters when !ns1_compat)
            if (!m_isNs1Compat)
            {
                m_count = 0;
                m_countBytes = 0;
            }
            return false;
        }
        m_traceDropReason(std::string(FORCED_MARK));
    }

    return GetInternalQueue(0)->Enqueue(item);
}

double
KredQueueDisc::Estimator(uint32_t nQueued, uint32_t m, double qAvg, double qW)
{
    double oldAve = qAvg;
    if (m > 1)
    {
        oldAve = qAvg * std::pow(1.0 - qW, m - 1);
    }
    const double newAve = oldAve * (1.0 - qW) + qW * static_cast<double>(nQueued);

    const double kqlenNew = static_cast<double>(nQueued);
    // A-02: in legacy mode we avoid real C++ UB by using 0.0 (non-persistent);
    // in fixed mode we track the previous arrival's instantaneous queue length.
    const double kqlenOld = m_legacy ? 0.0 : m_prevQLen;
    m_prevQLen = kqlenNew;

    const Time now = Simulator::Now();
    const bool due =
        m_legacy ? (now > m_lastSet + m_interval) : (!m_hasPrevUpdate || now >= m_lastSet + m_interval);

    if (m_somActive && due)
    {
        if (m_curQLenMethod == 1)
        {
            UpdateMaxKohonen(kqlenNew, kqlenOld, now);
        }
        else
        {
            UpdateMaxKohonen(newAve, oldAve, now);
        }
    }

    return (m_curQLenMethod == 1) ? kqlenNew : newAve;
}

void
KredQueueDisc::UpdateMaxKohonen(double newAve, double oldAve, Time now)
{
    const bool inZone = (m_minTh < newAve && newAve < m_maxTh);
    const double target = (m_targetQueue >= 0.0) ? m_targetQueue : 0.5 * (m_minTh + m_maxTh);

    if (m_trainSteps > 0 && !m_trainingFinished && m_trainCount < m_trainSteps)
    {
        if (m_trainPhase != Step1)
        {
            if (inZone)
            {
                m_status = Between;
                m_trainCount++;

                m_lastInput0 = oldAve;
                m_lastInput1 = newAve;
                const kred::SomPrediction pred = m_som.Predict({oldAve, newAve});
                if (pred.valid)
                {
                    m_lastWinner = pred.winner;
                    m_traceSomWinner = static_cast<uint32_t>(m_lastWinner);
                    m_curMaxP = pred.output[0];
                    const double stepSize = m_som.GetStepSize(m_lastWinner);
                    // A-09: legacy used N(0, 1) with StepSize=1.0; fixed uses ExploreSigma
                    const double exploreStd = m_legacy ? 1.0 : m_exploreSigma;
                    const double noise = m_nv->GetValue(0.0, exploreStd * exploreStd);
                    m_curMaxP += stepSize * noise;
                    if (m_curMaxP <= 0.0)
                    {
                        m_curMaxP = 0.01;
                    }
                    if (m_curMaxP > 1.0)
                    {
                        m_curMaxP = 1.0;
                    }
                    if (!m_legacy)
                    {
                        UpdateGentleParams();
                    }
                }
                m_trainPhase = Step1;
            }
            else
            {
                InitKred(newAve);
                m_trainPhase = Init1;
            }
        }
        else
        {
            if (inZone)
            {
                m_status = Between;
                // A-01: legacy score = -ave^2; fixed score = -(ave - target)^2
                const double scoreOld = m_legacy ? -(oldAve * oldAve)
                                                 : -((oldAve - target) * (oldAve - target));
                const double scoreNew = m_legacy ? -(newAve * newAve)
                                                 : -((newAve - target) * (newAve - target));
                const double dScore = scoreNew - scoreOld;
                const double dScoreMean = m_som.GetDScoreMean(m_lastWinner);
                if (dScore > dScoreMean)
                {
                    const double alpha = kred::SomMap::ComputeAlpha(m_trainCount, m_trainSteps);
                    const double sigma = kred::SomMap::ComputeSigma(m_trainCount, m_trainSteps);
                    m_som.TrainStep({m_lastInput0, m_lastInput1},
                                    {m_curMaxP},
                                    m_lastWinner,
                                    alpha,
                                    alpha,
                                    0.005,
                                    sigma);
                }
                constexpr double gamma = 0.05;
                m_som.SetDScoreMean(m_lastWinner, dScoreMean + gamma * (dScore - dScoreMean));

                if (!m_legacy)
                {
                    RecordConvergenceSample(newAve);
                    if (HasEarlyStopConverged())
                    {
                        m_trainingFinished = true;
                        NS_LOG_INFO("KRED early-stop convergence reached at step "
                                    << m_trainCount << ", t=" << now.GetSeconds() << "s");
                    }
                }
                m_trainPhase = Step2;
            }
            else
            {
                InitKred(newAve);
                m_trainPhase = Init2;
            }
        }

        if (m_trainCount >= m_trainSteps)
        {
            m_trainingFinished = true;
        }
        if (m_trainingFinished && !m_saveWeightFile.empty() && !m_weightsSaved)
        {
            std::string err;
            if (SaveSomWeights(m_saveWeightFile, &err))
            {
                m_weightsSaved = true;
            }
            else
            {
                NS_LOG_WARN("Failed to save SOM weights: " << err);
            }
        }
    }
    else
    {
        // Inference mode (or post-training frozen mode)
        if (inZone)
        {
            m_status = Between;
            const kred::SomPrediction pred = m_som.Predict({oldAve, newAve});
            if (pred.valid)
            {
                m_lastWinner = pred.winner;
                m_traceSomWinner = static_cast<uint32_t>(m_lastWinner);
                // A-11: legacy takes raw Output[0]; fixed clamps into [0.01, 1.0]
                m_curMaxP = m_legacy ? pred.output[0] : std::clamp(pred.output[0], 0.01, 1.0);
                // A-12: legacy freezes vC/vD at init; fixed recomputes them
                if (!m_legacy)
                {
                    UpdateGentleParams();
                }
            }
        }
        else if (!m_legacy)
        {
            // A-11: fixed mode continues adapting outside thresholds
            InitKred(newAve);
        }
    }

    m_lastSet = now;
    m_hasPrevUpdate = true;
    m_traceCurMaxP = m_curMaxP;
}

void
KredQueueDisc::InitKred(double newAve)
{
    if (newAve < m_minTh && m_status != Below)
    {
        m_status = Below;
        m_curMaxP = m_curMaxP / 3.0;
    }
    else if (newAve > m_maxTh && m_status != Above)
    {
        m_status = Above;
        m_curMaxP = m_curMaxP * 2.0;
    }

    if (m_curMaxP <= 0.0)
    {
        m_curMaxP = 0.01;
    }
    if (m_curMaxP > 1.0)
    {
        m_curMaxP = 1.0;
    }
    if (!m_legacy)
    {
        UpdateGentleParams();
    }
}

bool
KredQueueDisc::DropEarly(Ptr<QueueDiscItem> item, uint32_t /*qSize*/)
{
    const double prob1 = CalculatePNew();
    m_vProb = ModifyP(prob1, item->GetSize());
    const double u = m_uv->GetValue(0.0, 1.0);
    if (u <= m_vProb)
    {
        m_count = 0;
        m_countBytes = 0;
        return true;
    }
    return false;
}

double
KredQueueDisc::CalculatePNew() const
{
    double p = 0.0;
    if (m_isGentle && m_qAvg >= m_maxTh)
    {
        p = m_vC * m_qAvg + m_vD;
    }
    else if (!m_isGentle && m_qAvg >= m_maxTh)
    {
        p = 1.0;
    }
    else
    {
        p = (m_vA * m_qAvg + m_vB) * m_curMaxP;
    }
    if (p < 0.0)
    {
        p = 0.0;
    }
    if (p > 1.0)
    {
        p = 1.0;
    }
    return p;
}

double
KredQueueDisc::ModifyP(double p, uint32_t size) const
{
    double count1 = static_cast<double>(m_count);
    if (GetMaxSize().GetUnit() == QueueSizeUnit::BYTES)
    {
        count1 = static_cast<double>(m_countBytes) / static_cast<double>(m_meanPktSize);
    }

    if (m_isWait)
    {
        if (count1 * p < 1.0)
        {
            p = 0.0;
        }
        else if (count1 * p < 2.0)
        {
            p /= (2.0 - count1 * p);
        }
        else
        {
            p = 1.0;
        }
    }
    else
    {
        if (count1 * p < 1.0)
        {
            p /= (1.0 - count1 * p);
        }
        else
        {
            p = 1.0;
        }
    }

    if (GetMaxSize().GetUnit() == QueueSizeUnit::BYTES && p < 1.0)
    {
        p = (p * static_cast<double>(size)) / static_cast<double>(m_meanPktSize);
    }

    if (p < 0.0)
    {
        p = 0.0;
    }
    if (p > 1.0)
    {
        p = 1.0;
    }
    return p;
}

void
KredQueueDisc::RecordConvergenceSample(double newAve)
{
    if (m_earlyStopWindow == 0)
    {
        return;
    }
    m_recentAve.push_back(newAve);
    while (m_recentAve.size() > m_earlyStopWindow)
    {
        m_recentAve.pop_front();
    }
}

bool
KredQueueDisc::HasEarlyStopConverged() const
{
    if (m_earlyStopWindow == 0 || m_recentAve.size() < m_earlyStopWindow)
    {
        return false;
    }
    const double target = (m_targetQueue >= 0.0) ? m_targetQueue : 0.5 * (m_minTh + m_maxTh);
    if (target <= 0.0)
    {
        return false;
    }
    double maxRelErr = 0.0;
    for (double val : m_recentAve)
    {
        const double relErr = std::fabs(val - target) / target;
        if (relErr > maxRelErr)
        {
            maxRelErr = relErr;
        }
    }
    return maxRelErr <= m_earlyStopTolerance;
}

Ptr<QueueDiscItem>
KredQueueDisc::DoDequeue()
{
    NS_LOG_FUNCTION(this);
    if (GetInternalQueue(0)->IsEmpty())
    {
        m_idle = 1;
        m_idleTime = Simulator::Now();
        return nullptr;
    }
    m_idle = 0;
    return GetInternalQueue(0)->Dequeue();
}

Ptr<const QueueDiscItem>
KredQueueDisc::DoPeek()
{
    NS_LOG_FUNCTION(this);
    if (GetInternalQueue(0)->IsEmpty())
    {
        return nullptr;
    }
    return GetInternalQueue(0)->Peek();
}

} // namespace ns3
