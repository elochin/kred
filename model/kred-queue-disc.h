/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * ns-3.48 port of Kohonen-RED (KRED) from ns-2 (kred-ns2/kred.h, kred.cc).
 *
 * Design rationale:
 *   In ns-3.48, RedQueueDisc keeps all internal methods (DoEnqueue, Estimator,
 *   DropEarly, CalculatePNew, ModifyP) and state variables private with no
 *   protected hooks, and modifying src/ is forbidden. KredQueueDisc therefore
 *   derives directly from ns3::QueueDisc (SINGLE_INTERNAL_QUEUE).
 *
 * Dual mode (see doc/kred.md):
 *   - Legacy = true  : reproduces the algorithmic flaws of ns-2 kred.cc
 *                      (uncentered score -ave^2, [-30,30] init, output init 0,
 *                       ExploreSigma=1.0, unclamped inference & freeze outside
 *                       thresholds, frozen gentle vC/vD, strict now > lastSet+interval),
 *                      while remaining memory-safe, leak-free, UB-free, and
 *                      reproducible via ns-3 RNG streams.
 *   - Legacy = false : applies all audit fixes (target-centered score, matched
 *                      init, configurable ExploreSigma, clamped inference +
 *                      InitKred outside thresholds, dynamic gentle vC/vD,
 *                      persistent m_prevQLen, optional early stopping).
 */

#ifndef KRED_QUEUE_DISC_H
#define KRED_QUEUE_DISC_H

#include "som-map.h"

#include "ns3/boolean.h"
#include "ns3/data-rate.h"
#include "ns3/nstime.h"
#include "ns3/queue-disc.h"
#include "ns3/random-variable-stream.h"
#include "ns3/traced-callback.h"
#include "ns3/traced-value.h"

#include <cstdint>
#include <deque>
#include <string>

namespace ns3
{

/**
 * @ingroup traffic-control
 *
 * @brief Kohonen-RED (KRED) Active Queue Management queueing discipline.
 */
class KredQueueDisc : public QueueDisc
{
  public:
    /**
     * @brief Get the type ID.
     * @return the object TypeId
     */
    static TypeId GetTypeId();

    /**
     * @brief Construct a KRED queue disc.
     */
    KredQueueDisc();

    /**
     * @brief Destructor.
     */
    ~KredQueueDisc() override;

    /// Queue zone status used by InitKred.
    enum QueueStatus
    {
        Above,
        Between,
        Below
    };

    /// Internal drop classification.
    enum DropType
    {
        DTYPE_NONE,
        DTYPE_FORCED,
        DTYPE_UNFORCED
    };

    /// Training state machine (instance-local, fixes audit finding A-10).
    enum TrainPhase
    {
        Init1,
        Init2,
        Step1,
        Step2
    };

    /**
     * @brief Set RED thresholds.
     * @param minTh Minimum threshold (packets or bytes).
     * @param maxTh Maximum threshold (packets or bytes).
     */
    void SetTh(double minTh, double maxTh);

    /**
     * @brief Assign fixed random variable stream numbers to internal RNGs.
     * @param stream First stream index to use.
     * @return Number of stream indices assigned (2: uniform + normal).
     */
    int64_t AssignStreams(int64_t stream);

    /// @name Inspection & persistence helpers
    /// @{
    double GetQAvg() const;
    double GetCurMaxP() const;
    double GetDropProb() const;
    int64_t GetTrainCount() const;
    bool IsTrainingFinished() const;
    bool IsSomActive() const;
    bool IsLegacy() const;
    const kred::SomMap& GetSomMap() const;
    bool SaveSomWeights(const std::string& path, std::string* errMsg = nullptr) const;
    /// @}

    // Drop and mark reasons (aligned with RedQueueDisc)
    static constexpr const char* UNFORCED_DROP = "Unforced drop";
    static constexpr const char* FORCED_DROP = "Forced drop";
    static constexpr const char* UNFORCED_MARK = "Unforced mark";
    static constexpr const char* FORCED_MARK = "Forced mark";

  protected:
    /**
     * @brief Dispose of internal objects and flush weights if requested.
     */
    void DoDispose() override;

  private:
    bool DoEnqueue(Ptr<QueueDiscItem> item) override;
    Ptr<QueueDiscItem> DoDequeue() override;
    Ptr<const QueueDiscItem> DoPeek() override;
    bool CheckConfig() override;
    void InitializeParams() override;

    double Estimator(uint32_t nQueued, uint32_t m, double qAvg, double qW);
    void UpdateMaxKohonen(double newAve, double oldAve, Time now);
    void InitKred(double newAve);
    void UpdateGentleParams();
    bool DropEarly(Ptr<QueueDiscItem> item, uint32_t qSize);
    double CalculatePNew() const;
    double ModifyP(double p, uint32_t size) const;
    void RecordConvergenceSample(double newAve);
    bool HasEarlyStopConverged() const;

    // ** User-configured RED attributes
    uint32_t m_meanPktSize;
    uint32_t m_idlePktSize;
    bool m_isWait;
    bool m_isGentle;
    double m_minTh;
    double m_maxTh;
    double m_qW;
    double m_lInterm;
    bool m_isNs1Compat;
    DataRate m_linkBandwidth;
    Time m_linkDelay;
    bool m_useEcn;
    bool m_useHardDrop;

    // ** User-configured KRED / SOM attributes
    bool m_legacy;
    uint32_t m_somRows;
    uint32_t m_somCols;
    int64_t m_trainSteps; //!< >0: train for N steps, <0: inference from WeightFile, 0: plain RED
    Time m_interval;
    uint32_t m_curQLenMethod; //!< 0: EWMA queue length, 1: instantaneous queue length
    std::string m_weightFile;
    std::string m_saveWeightFile;
    double m_exploreSigma;
    double m_targetQueue; //!< <0: auto 0.5*(m_minTh + m_maxTh)
    uint32_t m_earlyStopWindow;
    double m_earlyStopTolerance;

    // ** RED internal state
    double m_vA;
    double m_vB;
    double m_vC;
    double m_vD;
    double m_ptc;
    double m_qAvg;
    double m_curMaxP;
    double m_vProb;
    uint32_t m_count;
    uint32_t m_countBytes;
    uint32_t m_old;
    uint32_t m_idle;
    Time m_idleTime;
    Time m_lastSet;
    QueueStatus m_status;

    // ** KRED / SOM internal state (per-instance, no globals)
    kred::SomMap m_som;
    TrainPhase m_trainPhase;
    int64_t m_trainCount;
    bool m_somActive;
    bool m_trainingFinished;
    bool m_weightsSaved;
    bool m_hasPrevUpdate;
    double m_prevQLen; //!< Persistent previous instantaneous queue length (fixes A-02)
    std::size_t m_lastWinner;
    double m_lastInput0;
    double m_lastInput1;
    std::deque<double> m_recentAve;

    // ** RNG streams (all randomness via ns-3, no rand()/time())
    Ptr<UniformRandomVariable> m_uv;
    Ptr<NormalRandomVariable> m_nv;

    // ** Trace sources
    TracedValue<uint32_t> m_traceCurQLen;
    TracedValue<double> m_traceAvgQLen;
    TracedValue<double> m_traceDropProb;
    TracedValue<double> m_traceCurMaxP;
    TracedValue<uint32_t> m_traceSomWinner;
    TracedCallback<std::string> m_traceDropReason;
};

} // namespace ns3

#endif // KRED_QUEUE_DISC_H
