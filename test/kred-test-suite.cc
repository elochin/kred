/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Unit, intrinsic-validation, audit-finding (A-01..A-19), and system tests
 * for the contrib/kred module (kred::SomMap and ns3::KredQueueDisc).
 */

#include "ns3/applications-module.h"
#include "ns3/boolean.h"
#include "ns3/config.h"
#include "ns3/data-rate.h"
#include "ns3/double.h"
#include "ns3/integer.h"
#include "ns3/internet-module.h"
#include "ns3/kred-helper.h"
#include "ns3/kred-queue-disc.h"
#include "ns3/packet.h"
#include "ns3/point-to-point-module.h"
#include "ns3/queue-size.h"
#include "ns3/random-variable-stream.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/som-map.h"
#include "ns3/string.h"
#include "ns3/test.h"
#include "ns3/traffic-control-helper.h"
#include "ns3/uinteger.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ns3;

namespace
{

class KredTestItem : public QueueDiscItem
{
  public:
    KredTestItem(Ptr<Packet> p, const Address& addr, bool ecnCapable = false)
        : QueueDiscItem(p, addr, 0),
          m_ecnCapable(ecnCapable)
    {
    }

    KredTestItem() = delete;
    KredTestItem(const KredTestItem&) = delete;
    KredTestItem& operator=(const KredTestItem&) = delete;

    void AddHeader() override
    {
    }

    bool Mark() override
    {
        return m_ecnCapable;
    }

  private:
    bool m_ecnCapable;
};

std::string
MakeTempPath(const std::string& tag)
{
    static uint64_t counter = 0;
    ++counter;
    return "/tmp/kred_test_" + std::to_string(getpid()) + "_" + std::to_string(counter) + "_" +
           tag + ".txt";
}

struct ScopedTempFile
{
    std::string path;

    explicit ScopedTempFile(const std::string& tag)
        : path(MakeTempPath(tag))
    {
    }

    ~ScopedTempFile()
    {
        std::remove(path.c_str());
    }
};

Ptr<KredQueueDisc>
MakeBasicKred(bool legacy,
              double minTh,
              double maxTh,
              uint32_t maxSizePkts,
              double qW,
              double lInterm,
              int64_t trainSteps,
              int64_t streamBase)
{
    Ptr<KredQueueDisc> qd = CreateObject<KredQueueDisc>();
    qd->SetAttribute("Legacy", BooleanValue(legacy));
    qd->SetAttribute("MinTh", DoubleValue(minTh));
    qd->SetAttribute("MaxTh", DoubleValue(maxTh));
    qd->SetAttribute("MaxSize", QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, maxSizePkts)));
    qd->SetAttribute("QW", DoubleValue(qW));
    qd->SetAttribute("LInterm", DoubleValue(lInterm));
    qd->SetAttribute("TrainSteps", IntegerValue(trainSteps));
    qd->SetAttribute("MeanPktSize", UintegerValue(1000));
    qd->SetAttribute("LinkBandwidth", DataRateValue(DataRate("5Mbps")));
    qd->SetAttribute("LinkDelay", TimeValue(MilliSeconds(30)));
    qd->SetAttribute("Interval", TimeValue(Seconds(0)));
    qd->AssignStreams(streamBase);
    return qd;
}

void
EnqueueN(Ptr<QueueDisc> qd, uint32_t count, uint32_t pktSize = 1000)
{
    Address addr;
    for (uint32_t i = 0; i < count; ++i)
    {
        qd->Enqueue(Create<KredTestItem>(Create<Packet>(pktSize), addr));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. SomDeterministicAndScheduleTestCase
// ---------------------------------------------------------------------------
class SomDeterministicAndScheduleTestCase : public TestCase
{
  public:
    SomDeterministicAndScheduleTestCase()
        : TestCase("SOM deterministic BMU, non-square indexing, neighborhood and decay schedules")
    {
    }

  private:
    void DoRun() override
    {
        // Hand-computed 2x2 BMU test
        kred::SomMap map(2, 2, 2, 1);
        map.SetInputWeight(0, 0, 0.0);
        map.SetInputWeight(0, 1, 0.0);
        map.SetOutputWeight(0, 0, 0.1);
        map.SetInputWeight(1, 0, 10.0);
        map.SetInputWeight(1, 1, 0.0);
        map.SetOutputWeight(1, 0, 0.2);
        map.SetInputWeight(2, 0, 0.0);
        map.SetInputWeight(2, 1, 10.0);
        map.SetOutputWeight(2, 0, 0.3);
        map.SetInputWeight(3, 0, 10.0);
        map.SetInputWeight(3, 1, 10.0);
        map.SetOutputWeight(3, 0, 0.4);

        auto p = map.Predict({8.0, 9.0});
        NS_TEST_ASSERT_MSG_EQ(p.valid, true, "Prediction must be valid");
        NS_TEST_ASSERT_MSG_EQ(p.winner, 3u, "Nearest neuron to (8,9) is unit 3 (10,10)");
        NS_TEST_ASSERT_MSG_EQ_TOL(p.distance, std::sqrt(5.0), 1e-12, "Exact Euclidean distance");
        NS_TEST_ASSERT_MSG_EQ_TOL(p.output[0], 0.4, 1e-12, "Exact output weight");

        // Tie-breaking: equidistant to unit 0 and unit 1 -> strict '<' picks first index (0)
        auto pTie = map.Predict({5.0, 0.0});
        NS_TEST_ASSERT_MSG_EQ(pTie.valid, true, "Tie prediction valid");
        NS_TEST_ASSERT_MSG_EQ(pTie.winner, 0u, "Tie must pick smallest index");

        // Non-square indexing A-03: 3x5 and 5x3 must map all cells bijectively
        kred::SomMap rect1(3, 5, 2, 1);
        std::size_t expected = 0;
        for (std::size_t r = 0; r < 3; ++r)
        {
            for (std::size_t c = 0; c < 5; ++c)
            {
                NS_TEST_ASSERT_MSG_EQ(rect1.Index(r, c), expected, "Row-major index 3x5");
                rect1.SetInputWeight(rect1.Index(r, c), 0, static_cast<double>(r));
                rect1.SetInputWeight(rect1.Index(r, c), 1, static_cast<double>(c));
                ++expected;
            }
        }
        NS_TEST_ASSERT_MSG_EQ(rect1.Predict({2.0, 4.0}).winner, 14u, "Last cell of 3x5");

        kred::SomMap rect2(5, 3, 2, 1);
        NS_TEST_ASSERT_MSG_EQ(rect2.Index(4, 2), 14u, "Last cell of 5x3");
        rect2.SetInputWeight(rect2.Index(4, 2), 0, 99.0);
        rect2.SetInputWeight(rect2.Index(4, 2), 1, 99.0);
        NS_TEST_ASSERT_MSG_EQ(rect2.Predict({98.0, 99.0}).winner, 14u, "5x3 lookup matches");

        // Neighborhood analytic checks (on 3x5, winner = (1,1) => idx 6)
        const double sigma = 2.0;
        NS_TEST_ASSERT_MSG_EQ_TOL(rect1.Neighborhood(6, 6, sigma), 1.0, 1e-12, "d=0 => 1");
        NS_TEST_ASSERT_MSG_EQ_TOL(rect1.Neighborhood(7, 6, sigma),
                                  std::exp(-1.0 / (2.0 * 4.0)),
                                  1e-12,
                                  "d=1");
        NS_TEST_ASSERT_MSG_EQ_TOL(rect1.Neighborhood(12, 6, sigma),
                                  std::exp(-2.0 / (2.0 * 4.0)),
                                  1e-12,
                                  "d=sqrt(2)");
        // A-13: sigma <= 0 / non-finite must never produce NaN
        NS_TEST_ASSERT_MSG_EQ(rect1.Neighborhood(6, 6, 0.0), 1.0, "sigma=0 winner => 1");
        NS_TEST_ASSERT_MSG_EQ(rect1.Neighborhood(7, 6, 0.0), 0.0, "sigma=0 other => 0");
        NS_TEST_ASSERT_MSG_EQ(rect1.Neighborhood(6, 6, -1.0), 1.0, "sigma<0 winner => 1");
        NS_TEST_ASSERT_MSG_EQ(rect1.Neighborhood(7, 6, -1.0), 0.0, "sigma<0 other => 0");
        NS_TEST_ASSERT_MSG_EQ(rect1.Neighborhood(999, 6, 1.0), 0.0, "OOB unitIdx => 0");

        // Decay schedules at boundaries: t<0, t=0, t=T/2, t=T, t>T
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeAlpha(-5, 100), 0.5, 1e-12, "alpha(t<0)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeAlpha(0, 100), 0.5, 1e-12, "alpha(0)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeAlpha(50, 100), 0.05, 1e-12, "alpha(T/2)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeAlpha(100, 100), 0.005, 1e-12, "alpha(T)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeAlpha(200, 100), 0.005, 1e-12, "alpha(t>T)");

        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeSigma(-5, 100), 6.0, 1e-12, "sigma(t<0)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeSigma(0, 100), 6.0, 1e-12, "sigma(0)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeSigma(50, 100),
                                  6.0 * std::sqrt(0.2),
                                  1e-12,
                                  "sigma(T/2)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeSigma(100, 100), 1.2, 1e-12, "sigma(T)");
        NS_TEST_ASSERT_MSG_EQ_TOL(kred::SomMap::ComputeSigma(200, 100), 1.2, 1e-12, "sigma(t>T)");
    }
};

// ---------------------------------------------------------------------------
// 2. SomConvergence2dTestCase
// ---------------------------------------------------------------------------
class SomConvergence2dTestCase : public TestCase
{
  public:
    SomConvergence2dTestCase()
        : TestCase("SOM 2D uniform convergence (QE and topographic error)")
    {
    }

  private:
    void DoRun() override
    {
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(1);
        Ptr<UniformRandomVariable> uv = CreateObject<UniformRandomVariable>();
        uv->SetStream(500);
        auto rngFn = [uv](double lo, double hi) { return uv->GetValue(lo, hi); };

        kred::SomMap map(10, 10, 2, 1);
        map.InitializeWeights(0.0, 1.0, 0.1, rngFn);

        std::vector<std::vector<double>> testSamples;
        testSamples.reserve(500);
        for (int i = 0; i < 500; ++i)
        {
            testSamples.push_back({uv->GetValue(0.0, 1.0), uv->GetValue(0.0, 1.0)});
        }

        const double te8Before = map.ComputeTopographicError(testSamples, true);
        const int64_t totalSteps = 5000;
        for (int64_t n = 1; n <= totalSteps; ++n)
        {
            std::vector<double> x = {uv->GetValue(0.0, 1.0), uv->GetValue(0.0, 1.0)};
            const auto pred = map.Predict(x);
            NS_TEST_ASSERT_MSG_EQ(pred.valid, true, "Prediction valid during training");
            const double alpha = kred::SomMap::ComputeAlpha(n, totalSteps);
            const double sigma = 4.0 * std::pow(0.2, static_cast<double>(n) / totalSteps);
            NS_TEST_ASSERT_MSG_EQ(map.TrainStep(x, {0.1}, pred.winner, alpha, alpha, 0.005, sigma),
                                  true,
                                  "TrainStep succeeds");
        }

        const double qeAfter = map.ComputeQuantizationError(testSamples);
        const double te4After = map.ComputeTopographicError(testSamples, false);
        const double te8After = map.ComputeTopographicError(testSamples, true);

        NS_TEST_ASSERT_MSG_LT(qeAfter, 0.12, "QE should be below 0.12 on [0,1]^2");
        NS_TEST_ASSERT_MSG_LT(te8After, 0.05, "TE-8 should be below 0.05 after ordering");
        NS_TEST_ASSERT_MSG_LT(te4After, 0.15, "TE-4 should be below 0.15 after ordering");
        NS_TEST_ASSERT_MSG_LT(te8After, te8Before, "TE-8 must improve strictly from random init");
    }
};

// ---------------------------------------------------------------------------
// 3. SomSerializationTestCase
// ---------------------------------------------------------------------------
class SomSerializationTestCase : public TestCase
{
  public:
    SomSerializationTestCase()
        : TestCase("SOM KRED_SOM_V1 bit-exact round-trip, legacy dump load, corruption rejection")
    {
    }

  private:
    void DoRun() override
    {
        Ptr<UniformRandomVariable> uv = CreateObject<UniformRandomVariable>();
        uv->SetStream(600);
        auto rngFn = [uv](double lo, double hi) { return uv->GetValue(lo, hi); };

        // Non-square 4x7 bit-exact round-trip (also exercises A-03 & A-04)
        kred::SomMap orig(4, 7, 2, 1);
        orig.InitializeWeights(100.0, 150.0, 0.12345678901234567, rngFn);
        orig.SetStepSize(17, 0.4242424242424242);
        orig.SetDScoreMean(17, -12.34567890123456);

        kred::SomMetadata meta;
        meta.rows = 4;
        meta.cols = 7;
        meta.inputDim = 2;
        meta.outputDim = 1;
        meta.seed = 42;
        meta.run = 3;
        meta.legacy = false;
        meta.minTh = 100.0;
        meta.maxTh = 150.0;
        meta.trainSteps = 1234;

        ScopedTempFile tmp("v1");
        std::string err;
        NS_TEST_ASSERT_MSG_EQ(orig.SaveToFile(tmp.path, meta, &err), true, "SaveToFile ok");

        kred::SomMap loaded(4, 7, 2, 1);
        kred::SomMetadata loadedMeta;
        NS_TEST_ASSERT_MSG_EQ(loaded.LoadFromFile(tmp.path, &loadedMeta, &err),
                              true,
                              "LoadFromFile ok");
        NS_TEST_ASSERT_MSG_EQ(loadedMeta.seed, 42u, "Metadata seed");
        NS_TEST_ASSERT_MSG_EQ(loadedMeta.run, 3u, "Metadata run");
        NS_TEST_ASSERT_MSG_EQ(loadedMeta.trainSteps, 1234, "Metadata trainSteps");
        for (std::size_t i = 0; i < orig.GetUnits(); ++i)
        {
            NS_TEST_ASSERT_MSG_EQ(loaded.GetInputWeight(i, 0),
                                  orig.GetInputWeight(i, 0),
                                  "Bit-exact w0");
            NS_TEST_ASSERT_MSG_EQ(loaded.GetInputWeight(i, 1),
                                  orig.GetInputWeight(i, 1),
                                  "Bit-exact w1");
            NS_TEST_ASSERT_MSG_EQ(loaded.GetOutputWeight(i, 0),
                                  orig.GetOutputWeight(i, 0),
                                  "Bit-exact w_out");
            NS_TEST_ASSERT_MSG_EQ(loaded.GetStepSize(i), orig.GetStepSize(i), "Bit-exact step");
            NS_TEST_ASSERT_MSG_EQ(loaded.GetDScoreMean(i),
                                  orig.GetDScoreMean(i),
                                  "Bit-exact dScoreMean");
        }

        // Reject incompatible dimensions and preserve existing map state (atomicity)
        kred::SomMap wrongDims(5, 7, 2, 1);
        wrongDims.SetOutputWeight(0, 0, 0.77);
        NS_TEST_ASSERT_MSG_EQ(wrongDims.LoadFromFile(tmp.path, nullptr, &err),
                              false,
                              "Dimension mismatch must fail");
        NS_TEST_ASSERT_MSG_EQ_TOL(wrongDims.GetOutputWeight(0, 0),
                                  0.77,
                                  1e-12,
                                  "Failed load must not mutate existing map");

        // Reject missing, empty, bad magic, truncated, NaN, trailing garbage
        NS_TEST_ASSERT_MSG_EQ(loaded.LoadFromFile("/tmp/does_not_exist_kred_xyz.txt", nullptr, &err),
                              false,
                              "Missing file must fail");

        auto writeAndExpectFail = [&](const std::string& tag, const std::string& content) {
            ScopedTempFile bad(tag);
            {
                std::ofstream ofs(bad.path);
                ofs << content;
            }
            NS_TEST_ASSERT_MSG_EQ(loaded.LoadFromFile(bad.path, nullptr, &err),
                                  false,
                                  std::string("Corrupted file must fail: ") + tag);
        };

        writeAndExpectFail("empty", "");
        writeAndExpectFail("badmagic", "NOT_A_HEADER\n");
        writeAndExpectFail("truncated",
                           "KRED_SOM_V1\nrows 4\ncols 7\ninput_dim 2\noutput_dim 1\ndata\n1 2 3 4 5\n");
        writeAndExpectFail("nan",
                           "KRED_SOM_V1\nrows 4\ncols 7\ninput_dim 2\noutput_dim 1\ndata\nnan 0 0 1 0\n");

        // Trailing garbage appended to a valid file
        {
            std::ofstream ofs(tmp.path, std::ios::app);
            ofs << "extra_garbage\n";
        }
        NS_TEST_ASSERT_MSG_EQ(loaded.LoadFromFile(tmp.path, nullptr, &err),
                              false,
                              "Trailing garbage must fail");

        // Legacy flat dump compatibility (25x25x3 floats)
        ScopedTempFile legacyTmp("legacy_flat");
        {
            std::ofstream ofs(legacyTmp.path);
            for (std::size_t i = 0; i < 625; ++i)
            {
                ofs << (100.0 + i * 0.01) << ' ' << (101.0 + i * 0.01) << ' ' << 0.25 << ' ';
            }
        }
        kred::SomMap legacyMap(25, 25, 2, 1);
        kred::SomMetadata legMeta;
        NS_TEST_ASSERT_MSG_EQ(legacyMap.LoadFromFile(legacyTmp.path, &legMeta, &err),
                              true,
                              "Legacy flat dump loads");
        NS_TEST_ASSERT_MSG_EQ(legMeta.legacy, true, "Legacy flag inferred");
        NS_TEST_ASSERT_MSG_EQ_TOL(legacyMap.GetInputWeight(0, 0), 100.0, 1e-12, "Legacy w0");
        NS_TEST_ASSERT_MSG_EQ_TOL(legacyMap.GetOutputWeight(624, 0), 0.25, 1e-12, "Legacy out");
    }
};

// ---------------------------------------------------------------------------
// 4. SomReproducibilityAndEdgeCasesTestCase
// ---------------------------------------------------------------------------
class SomReproducibilityAndEdgeCasesTestCase : public TestCase
{
  public:
    SomReproducibilityAndEdgeCasesTestCase()
        : TestCase("SOM reproducibility by seed and boundary edge cases")
    {
    }

  private:
    void DoRun() override
    {
        auto buildWithSeed = [](uint32_t seed) {
            RngSeedManager::SetSeed(seed);
            RngSeedManager::SetRun(1);
            Ptr<UniformRandomVariable> uv = CreateObject<UniformRandomVariable>();
            uv->SetStream(700);
            kred::SomMap m(6, 6, 2, 1);
            m.InitializeWeights(0.0, 10.0, 0.1,
                                [uv](double lo, double hi) { return uv->GetValue(lo, hi); });
            return m;
        };

        auto m1 = buildWithSeed(111);
        auto m2 = buildWithSeed(111);
        auto m3 = buildWithSeed(222);

        bool anyDiff = false;
        for (std::size_t i = 0; i < m1.GetUnits(); ++i)
        {
            NS_TEST_ASSERT_MSG_EQ(m1.GetInputWeight(i, 0),
                                  m2.GetInputWeight(i, 0),
                                  "Same seed must yield identical weights");
            if (m1.GetInputWeight(i, 0) != m3.GetInputWeight(i, 0))
            {
                anyDiff = true;
            }
        }
        NS_TEST_ASSERT_MSG_EQ(anyDiff, true, "Different seeds must yield different maps");

        // A-14: NaN / Inf / wrong dim must be rejected safely without mutating weights
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const double w0Before = m1.GetInputWeight(0, 0);
        NS_TEST_ASSERT_MSG_EQ(m1.Predict({nan, 0.0}).valid, false, "NaN input invalid");
        NS_TEST_ASSERT_MSG_EQ(m1.Predict({0.0, inf}).valid, false, "Inf input invalid");
        NS_TEST_ASSERT_MSG_EQ(m1.Predict({1.0}).valid, false, "Wrong dim invalid");
        NS_TEST_ASSERT_MSG_EQ(m1.TrainStep({nan, 0.0}, {0.1}, 0, 0.1, 0.1, 0.005, 1.0),
                              false,
                              "TrainStep rejects NaN input");
        NS_TEST_ASSERT_MSG_EQ(m1.TrainStep({0.0, 0.0}, {nan}, 0, 0.1, 0.1, 0.005, 1.0),
                              false,
                              "TrainStep rejects NaN target");
        NS_TEST_ASSERT_MSG_EQ(m1.GetInputWeight(0, 0), w0Before, "Rejected TrainStep keeps weights");

        // Zero dimension must throw
        bool threw = false;
        try
        {
            kred::SomMap bad(0, 5, 2, 1);
            (void)bad;
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        NS_TEST_ASSERT_MSG_EQ(threw, true, "Zero rows must throw std::invalid_argument");

        // Single-neuron 1x1 SOM
        kred::SomMap single(1, 1, 2, 1);
        single.SetInputWeight(0, 0, 10.0);
        single.SetInputWeight(0, 1, 20.0);
        single.SetOutputWeight(0, 0, 0.3);
        auto sp = single.Predict({1e6, -1e6});
        NS_TEST_ASSERT_MSG_EQ(sp.valid, true, "Extreme finite inputs valid");
        NS_TEST_ASSERT_MSG_EQ(sp.winner, 0u, "1x1 winner always 0");
        NS_TEST_ASSERT_MSG_EQ(single.ComputeTopographicError({{1.0, 2.0}}, false),
                              0.0,
                              "1x1 TE is 0");
    }
};

// ---------------------------------------------------------------------------
// 5. KredQueueBasicAndFifoTestCase
// ---------------------------------------------------------------------------
class KredQueueBasicAndFifoTestCase : public TestCase
{
  public:
    KredQueueBasicAndFifoTestCase()
        : TestCase("KredQueueDisc empty and full, FIFO order, conservation, MinTh and MaxTh drop bounds")
    {
    }

  private:
    void DoRun() override
    {
        // Empty queue
        auto qd = MakeBasicKred(false, 10.0, 20.0, 5, 1.0, 10.0, 0, 10);
        qd->SetAttribute("Gentle", BooleanValue(false));
        qd->Initialize();

        NS_TEST_ASSERT_MSG_EQ(qd->Peek(), nullptr, "Peek on empty queue returns nullptr");
        NS_TEST_ASSERT_MSG_EQ(qd->Dequeue(), nullptr, "Dequeue on empty queue returns nullptr");

        // FIFO order + overflow at capacity 5 (qW=1.0, MinTh=10 => zero early drops)
        Address addr;
        std::vector<uint64_t> sentUids;
        for (int i = 0; i < 8; ++i)
        {
            Ptr<Packet> p = Create<Packet>(1000);
            sentUids.push_back(p->GetUid());
            qd->Enqueue(Create<KredTestItem>(p, addr));
        }
        NS_TEST_ASSERT_MSG_EQ(qd->GetCurrentSize().GetValue(), 5u, "Queue capped at MaxSize=5");
        const auto st = qd->GetStats();
        NS_TEST_ASSERT_MSG_EQ(st.nTotalReceivedPackets,
                              st.nTotalEnqueuedPackets + st.nTotalDroppedPacketsBeforeEnqueue,
                              "Conservation: received == enqueued + dropped_before");
        NS_TEST_ASSERT_MSG_EQ(st.GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP),
                              0u,
                              "Zero unforced drops below MinTh");
        NS_TEST_ASSERT_MSG_EQ(st.GetNDroppedPackets(QueueDisc::INTERNAL_QUEUE_DROP),
                              3u,
                              "3 packets dropped by full internal queue");

        for (int i = 0; i < 5; ++i)
        {
            Ptr<QueueDiscItem> item = qd->Dequeue();
            NS_TEST_ASSERT_MSG_NE(item, nullptr, "Expected queued packet");
            NS_TEST_ASSERT_MSG_EQ(item->GetPacket()->GetUid(), sentUids[i], "Strict FIFO order");
        }
        const auto stEnd = qd->GetStats();
        NS_TEST_ASSERT_MSG_EQ(stEnd.nTotalEnqueuedPackets,
                              stEnd.nTotalDequeuedPackets + qd->GetCurrentSize().GetValue(),
                              "Conservation: enqueued == dequeued + remaining");

        // Forced drops above MaxTh (Gentle=false)
        auto qdHard = MakeBasicKred(false, 2.0, 5.0, 20, 1.0, 10.0, 0, 20);
        qdHard->SetAttribute("Gentle", BooleanValue(false));
        qdHard->Initialize();
        EnqueueN(qdHard, 10);
        NS_TEST_ASSERT_MSG_GT(qdHard->GetStats().GetNDroppedPackets(KredQueueDisc::FORCED_DROP),
                              0u,
                              "Forced drops must occur above MaxTh (Gentle=false)");

        // Gentle=true: forced drop only above 2*MaxTh = 10
        auto qdGentle = MakeBasicKred(false, 2.0, 5.0, 25, 1.0, 10.0, 0, 30);
        qdGentle->SetAttribute("Gentle", BooleanValue(true));
        qdGentle->Initialize();
        EnqueueN(qdGentle, 15);
        NS_TEST_ASSERT_MSG_GT(qdGentle->GetStats().GetNDroppedPackets(KredQueueDisc::FORCED_DROP),
                              0u,
                              "Forced drops must occur above 2*MaxTh (Gentle=true)");
    }
};

// ---------------------------------------------------------------------------
// 6. KredEwmaAndIdleTestCase
// ---------------------------------------------------------------------------
class KredEwmaAndIdleTestCase : public TestCase
{
  public:
    KredEwmaAndIdleTestCase()
        : TestCase("KredQueueDisc EWMA accuracy against independent formula including idle time")
    {
    }

  private:
    void DoRun() override
    {
        const double qW = 0.05;
        const double bwBps = 8.0e6; // 8 Mbps / (8*1000) = 1000 pkt/s exact
        auto qd = MakeBasicKred(false, 100.0, 150.0, 200, qW, 10.0, 0, 40);
        qd->SetAttribute("LinkBandwidth", DataRateValue(DataRate("8Mbps")));
        qd->Initialize();

        const double ptc = bwBps / (8.0 * 1000.0); // 1000.0 pkts/s
        double refAve = 0.0;

        // Enqueue 5 packets actively (1st packet exits idle at t=0 => m=0)
        for (int nQueued = 0; nQueued < 5; ++nQueued)
        {
            refAve = refAve * (1.0 - qW) + qW * static_cast<double>(nQueued);
            EnqueueN(qd, 1);
            NS_TEST_ASSERT_MSG_EQ_TOL(qd->GetQAvg(), refAve, 1e-12, "Active EWMA mismatch");
        }

        // Drain to empty at t=0 -> becomes idle on extra Dequeue()
        for (int i = 0; i < 5; ++i)
        {
            NS_TEST_ASSERT_MSG_NE(qd->Dequeue(), nullptr, "Drain queued packet");
        }
        NS_TEST_ASSERT_MSG_EQ(qd->Dequeue(), nullptr, "Empty dequeue enters idle state");

        // Advance simulation time by 0.05 s => m = floor(1000 * 0.05) = 50 idle arrivals
        Simulator::Schedule(MilliSeconds(50), [&]() {
            const uint32_t m = static_cast<uint32_t>(ptc * 0.05);
            refAve = refAve * std::pow(1.0 - qW, m + 1) + qW * 0.0;
            EnqueueN(qd, 1);
            NS_TEST_ASSERT_MSG_EQ_TOL(qd->GetQAvg(), refAve, 1e-12, "Post-idle EWMA mismatch");

            // Next active arrival with nQueued=1
            refAve = refAve * (1.0 - qW) + qW * 1.0;
            EnqueueN(qd, 1);
            NS_TEST_ASSERT_MSG_EQ_TOL(qd->GetQAvg(),
                                      refAve,
                                      1e-12,
                                      "Post-idle next active EWMA mismatch");
        });

        Simulator::Stop(MilliSeconds(100));
        Simulator::Run();
        Simulator::Destroy();
    }
};

// ---------------------------------------------------------------------------
// 7. KredStatisticalDropRateTestCase
// ---------------------------------------------------------------------------
class KredStatisticalDropRateTestCase : public TestCase
{
  public:
    KredStatisticalDropRateTestCase()
        : TestCase("KredQueueDisc empirical drop rate converges to theoretical p_a (Wait false and true)")
    {
    }

  private:
    double RunTrial(bool waitMode, uint32_t nTrials)
    {
        auto qd = MakeBasicKred(false, 10.0, 20.0, 100, 1.0, 5.0, 0, waitMode ? 80 : 70);
        qd->SetAttribute("Wait", BooleanValue(waitMode));
        qd->SetAttribute("Gentle", BooleanValue(true));
        qd->Initialize();

        // Pre-fill 15 packets so nQueued == 15 -> qAvg == 15 -> p_b = (15-10)/(20-10)*0.2 = 0.1
        EnqueueN(qd, 15);
        // Trigger first crossing above MinTh (m_old flips 0 -> 1, count becomes 1)
        if (qd->Enqueue(Create<KredTestItem>(Create<Packet>(1000), Address())))
        {
            qd->Dequeue();
        }

        const uint32_t beforeDrop = qd->GetStats().GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP);
        for (uint32_t i = 0; i < nTrials; ++i)
        {
            if (qd->Enqueue(Create<KredTestItem>(Create<Packet>(1000), Address())))
            {
                qd->Dequeue();
            }
        }
        const uint32_t afterDrop = qd->GetStats().GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP);
        return static_cast<double>(afterDrop - beforeDrop) / static_cast<double>(nTrials);
    }

    void DoRun() override
    {
        // p_b = 0.1 => K = 1/p_b = 10
        // Wait = false: because m_count++ precedes DropEarly and resets to 0 on drop,
        //               P(drop at count=k) = 1/(K-k) for k=1..K-1 (uniform on {1..K-1})
        //               => E[X] = K/2 = 5.0 => long-run drop rate = 2/K = 2*p_b = 0.2000
        const double obsNoWait = RunTrial(false, 20000);
        const double theoNoWait = 0.2;
        NS_TEST_ASSERT_MSG_EQ_TOL(obsNoWait,
                                  theoNoWait,
                                  0.015,
                                  "Wait=false drop rate should converge to 2*p_b=0.2000");

        // Wait = true: P(drop=0) for count < K; uniform on {K..2K-1} => E[X] = (3K-1)/2 = 14.5
        //              => long-run drop rate = 2/(3K-1) = 2/29 = 0.0689655...
        const double obsWait = RunTrial(true, 20000);
        const double theoWait = 2.0 / 29.0;
        NS_TEST_ASSERT_MSG_EQ_TOL(obsWait,
                                  theoWait,
                                  0.008,
                                  "Wait=true drop rate should converge to 2/(3K-1)=2/29");

        // Exact analytic DropProbability trace check for the first DropEarly call after crossing
        // MinTh=10 with qW=1.0, MaxTh=20, LInterm=5 (max_p=0.2):
        //   packets 1..11 fill nQueued=0..10 (packet 11 has qAvg=10==MinTh -> sets old=1, count=1)
        //   packet 12 arrives with nQueued=11 -> qAvg=11, count=2, p_b=0.02
        //   => p_a = 0.02 / (1 - 2*0.02) = 0.02 / 0.96
        auto qd = MakeBasicKred(false, 10.0, 20.0, 100, 1.0, 5.0, 0, 90);
        qd->SetAttribute("Wait", BooleanValue(false));
        qd->Initialize();
        double lastProb = -1.0;
        qd->TraceConnectWithoutContext("DropProbability",
                                       MakeBoundCallback(
                                           +[](double* dst, double, double n) { *dst = n; },
                                           &lastProb));
        EnqueueN(qd, 12);
        NS_TEST_ASSERT_MSG_EQ_TOL(lastProb,
                                  0.02 / (1.0 - 2.0 * 0.02),
                                  1e-12,
                                  "Exact p_a at count=2 (Wait=false, qAvg=11)");
    }
};

// ---------------------------------------------------------------------------
// 8. KredAuditLegacyVsFixedPart1TestCase (A-01..A-10)
// ---------------------------------------------------------------------------
class KredAuditLegacyVsFixedPart1TestCase : public TestCase
{
  public:
    KredAuditLegacyVsFixedPart1TestCase()
        : TestCase("Audit findings A-01..A-10: Legacy vs Fixed differentiation")
    {
    }

  private:
    void DoRun() override
    {
        // A-01: Score -ave^2 (Legacy) vs -(ave - target)^2 (Fixed)
        // Moving from 110 -> 120 toward target 125:
        //   Fixed: dScore = -(120-125)^2 - (-(110-125)^2) = -25 + 225 = +200 > 0 => updates output
        //   Legacy: dScore = -120^2 - (-110^2) = -14400 + 12100 = -2300 < 0 => NO update
        auto qdFixed = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, 100, 100);
        auto qdLegacy = MakeBasicKred(true, 100.0, 150.0, 200, 1.0, 10.0, 100, 100);
        qdFixed->Initialize();
        qdLegacy->Initialize();

        // A-08: Initial weights range check right after Initialize()
        NS_TEST_ASSERT_MSG_EQ_TOL(qdLegacy->GetSomMap().GetOutputWeight(0, 0),
                                  0.0,
                                  1e-12,
                                  "A-08 Legacy output weights init to 0.0");
        NS_TEST_ASSERT_MSG_EQ_TOL(qdFixed->GetSomMap().GetOutputWeight(0, 0),
                                  0.1,
                                  1e-12,
                                  "A-08 Fixed output weights init to 1/LInterm=0.1");
        NS_TEST_ASSERT_MSG_LT(qdLegacy->GetSomMap().GetInputWeight(0, 0),
                              31.0,
                              "A-08 Legacy input weights in [-30,30]");
        NS_TEST_ASSERT_MSG_GT(qdFixed->GetSomMap().GetInputWeight(0, 0),
                              99.9,
                              "A-08 Fixed input weights in [MinTh,MaxTh]");

        // Feed 110 then 120 with t strictly advancing
        EnqueueN(qdFixed, 110);
        EnqueueN(qdLegacy, 110);
        const double fixedOutBefore = qdFixed->GetSomMap().GetOutputWeight(0, 0);
        const double legacyOutBefore = qdLegacy->GetSomMap().GetOutputWeight(0, 0);

        Simulator::Schedule(MilliSeconds(1), [&]() {
            EnqueueN(qdFixed, 1); // Step1 at q~110
            EnqueueN(qdLegacy, 1);
        });
        Simulator::Schedule(MilliSeconds(2), [&]() {
            EnqueueN(qdFixed, 10); // Step2 at q~120
            EnqueueN(qdLegacy, 10);
        });
        Simulator::Stop(MilliSeconds(5));
        Simulator::Run();
        Simulator::Destroy();

        bool fixedChanged = false;
        bool legacyChanged = false;
        for (std::size_t i = 0; i < qdFixed->GetSomMap().GetUnits(); ++i)
        {
            if (std::fabs(qdFixed->GetSomMap().GetOutputWeight(i, 0) - fixedOutBefore) > 1e-12)
            {
                fixedChanged = true;
            }
            if (std::fabs(qdLegacy->GetSomMap().GetOutputWeight(i, 0) - legacyOutBefore) > 1e-12)
            {
                legacyChanged = true;
            }
        }
        NS_TEST_ASSERT_MSG_EQ(fixedChanged,
                              true,
                              "A-01 Fixed mode must update SOM when moving 110->120 toward 125");
        NS_TEST_ASSERT_MSG_EQ(legacyChanged,
                              false,
                              "A-01 Legacy mode must NOT update SOM when moving 110->120 (-ave^2)");

        // A-02: CurQLenMethod=1 persistent prevQLen (Fixed) vs 0.0 (Legacy)
        kred::SomMap mA02(1, 2, 2, 1);
        mA02.SetInputWeight(0, 0, 0.0);
        mA02.SetInputWeight(0, 1, 120.0);
        mA02.SetOutputWeight(0, 0, 0.2);
        mA02.SetInputWeight(1, 0, 120.0);
        mA02.SetInputWeight(1, 1, 120.0);
        mA02.SetOutputWeight(1, 0, 0.7);
        ScopedTempFile fA02("a02");
        kred::SomMetadata metaA02;
        metaA02.rows = 1;
        metaA02.cols = 2;
        metaA02.inputDim = 2;
        metaA02.outputDim = 1;
        NS_TEST_ASSERT_MSG_EQ(mA02.SaveToFile(fA02.path, metaA02), true, "Save A-02 map");

        auto qA02Fixed = MakeBasicKred(false, 100.0, 150.0, 200, 0.1, 10.0, -1, 110);
        auto qA02Legacy = MakeBasicKred(true, 100.0, 150.0, 200, 0.1, 10.0, -1, 110);
        for (auto q : {qA02Fixed, qA02Legacy})
        {
            q->SetAttribute("SomRows", UintegerValue(1));
            q->SetAttribute("SomCols", UintegerValue(2));
            q->SetAttribute("CurQLenMethod", UintegerValue(1));
            q->SetAttribute("WeightFile", StringValue(fA02.path));
            q->Initialize();
        }
        // Build queue to 120 packets at t=1ms, then trigger SOM update at t=2ms (isolating A-02 from A-16)
        Simulator::Schedule(MilliSeconds(1), [&]() {
            EnqueueN(qA02Fixed, 120);
            EnqueueN(qA02Legacy, 120);
        });
        Simulator::Schedule(MilliSeconds(2), [&]() {
            EnqueueN(qA02Fixed, 1);
            EnqueueN(qA02Legacy, 1);
        });
        Simulator::Stop(MilliSeconds(5));
        Simulator::Run();
        Simulator::Destroy();
        NS_TEST_ASSERT_MSG_EQ_TOL(qA02Fixed->GetCurMaxP(),
                                  0.7,
                                  1e-12,
                                  "A-02 Fixed tracks prevQLen (~120,120) -> unit 1 (0.7)");
        NS_TEST_ASSERT_MSG_EQ_TOL(qA02Legacy->GetCurMaxP(),
                                  0.2,
                                  1e-12,
                                  "A-02 Legacy uses kqlenOld=0.0 (0,120) -> unit 0 (0.2)");

        // A-09: Exploration spread (Legacy sigma=1.0 hits clamp far more than Fixed ExploreSigma=0.05)
        int legacyClamps = 0;
        int fixedClamps = 0;
        for (int trial = 0; trial < 30; ++trial)
        {
            auto qL = MakeBasicKred(true, 100.0, 150.0, 200, 1.0, 10.0, 50, 200 + trial * 4);
            auto qF = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, 50, 200 + trial * 4);
            qF->SetAttribute("ExploreSigma", DoubleValue(0.05));
            qL->Initialize();
            qF->Initialize();
            EnqueueN(qL, 120);
            EnqueueN(qF, 120);
            Simulator::Schedule(MilliSeconds(1), [&]() {
                EnqueueN(qL, 1);
                EnqueueN(qF, 1);
            });
            Simulator::Stop(MilliSeconds(2));
            Simulator::Run();
            Simulator::Destroy();
            if (qL->GetCurMaxP() == 0.01 || qL->GetCurMaxP() == 1.0)
            {
                ++legacyClamps;
            }
            if (qF->GetCurMaxP() == 0.01 || qF->GetCurMaxP() == 1.0)
            {
                ++fixedClamps;
            }
        }
        NS_TEST_ASSERT_MSG_GT(legacyClamps,
                              fixedClamps,
                              "A-09 Legacy sigma=1.0 must saturate clamps far more than Fixed");

        // A-10: Two interleaved instances keep independent training counters
        auto inst1 = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, 50, 400);
        auto inst2 = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, 50, 410);
        inst1->Initialize();
        inst2->Initialize();
        EnqueueN(inst1, 120);
        EnqueueN(inst2, 10); // below MinTh
        Simulator::Schedule(MilliSeconds(1), [&]() { EnqueueN(inst1, 1); });
        Simulator::Stop(MilliSeconds(2));
        Simulator::Run();
        Simulator::Destroy();
        NS_TEST_ASSERT_MSG_GT(inst1->GetTrainCount(), 0, "A-10 inst1 trained");
        NS_TEST_ASSERT_MSG_EQ(inst2->GetTrainCount(), 0, "A-10 inst2 unaffected by inst1");
    }
};

// ---------------------------------------------------------------------------
// 9. KredAuditLegacyVsFixedPart2TestCase (A-11, A-12, A-15, A-16, A-17)
// ---------------------------------------------------------------------------
class KredAuditLegacyVsFixedPart2TestCase : public TestCase
{
  public:
    KredAuditLegacyVsFixedPart2TestCase()
        : TestCase("Audit findings A-11, A-12, A-15, A-16, A-17: Legacy vs Fixed")
    {
    }

  private:
    void DoRun() override
    {
        // Prepare 1x1 weight file with out-of-range output = 2.5
        kred::SomMap overMap(1, 1, 2, 1);
        overMap.SetInputWeight(0, 0, 125.0);
        overMap.SetInputWeight(0, 1, 125.0);
        overMap.SetOutputWeight(0, 0, 2.5);
        ScopedTempFile fOver("over25");
        kred::SomMetadata meta;
        meta.rows = 1;
        meta.cols = 1;
        meta.inputDim = 2;
        meta.outputDim = 1;
        NS_TEST_ASSERT_MSG_EQ(overMap.SaveToFile(fOver.path, meta), true, "Save over25 map");

        auto qL = MakeBasicKred(true, 100.0, 150.0, 200, 1.0, 10.0, -1, 500);
        auto qF = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, -1, 500);
        for (auto q : {qL, qF})
        {
            q->SetAttribute("SomRows", UintegerValue(1));
            q->SetAttribute("SomCols", UintegerValue(1));
            q->SetAttribute("WeightFile", StringValue(fOver.path));
            q->Initialize();
            // A-15: eager load in InitializeParams()
            NS_TEST_ASSERT_MSG_EQ(q->IsSomActive(), true, "A-15 SOM active right after Initialize");
        }
        NS_TEST_ASSERT_MSG_EQ(std::filesystem::exists("kred-traces.tr"),
                              false,
                              "A-15 No stray kred-traces.tr file created");

        // A-11: Inside (100,150), Legacy takes raw 2.5; Fixed clamps to 1.0
        // Fill at t=1ms, then trigger update at t=2ms (isolating A-11 from A-16 strict '>')
        Simulator::Schedule(MilliSeconds(1), [&]() {
            EnqueueN(qL, 120);
            EnqueueN(qF, 120);
        });
        Simulator::Schedule(MilliSeconds(2), [&]() {
            EnqueueN(qL, 1);
            EnqueueN(qF, 1);
        });
        Simulator::Stop(MilliSeconds(3));
        Simulator::Run();
        Simulator::Destroy();

        NS_TEST_ASSERT_MSG_EQ_TOL(qL->GetCurMaxP(), 2.5, 1e-12, "A-11 Legacy accepts raw out=2.5");
        NS_TEST_ASSERT_MSG_EQ_TOL(qF->GetCurMaxP(), 1.0, 1e-12, "A-11 Fixed clamps out to 1.0");

        // A-12: Gentle mode dynamic vC/vD recomputation when CurMaxP changes 0.1 -> 0.5
        kred::SomMap halfMap(1, 1, 2, 1);
        halfMap.SetInputWeight(0, 0, 125.0);
        halfMap.SetInputWeight(0, 1, 125.0);
        halfMap.SetOutputWeight(0, 0, 0.5);
        ScopedTempFile fHalf("half05");
        NS_TEST_ASSERT_MSG_EQ(halfMap.SaveToFile(fHalf.path, meta), true, "Save half05 map");

        auto qgL = MakeBasicKred(true, 100.0, 150.0, 300, 1.0, 10.0, -1, 520);
        auto qgF = MakeBasicKred(false, 100.0, 150.0, 300, 1.0, 10.0, -1, 520);
        for (auto q : {qgL, qgF})
        {
            q->SetAttribute("SomRows", UintegerValue(1));
            q->SetAttribute("SomCols", UintegerValue(1));
            q->SetAttribute("Gentle", BooleanValue(true));
            q->SetAttribute("Wait", BooleanValue(false));
            q->SetAttribute("WeightFile", StringValue(fHalf.path));
            q->Initialize();
        }
        // Step 1: fill to 125 at t=1ms, then trigger CurMaxP=0.5 update at t=2ms
        Simulator::Schedule(MilliSeconds(1), [&]() {
            EnqueueN(qgL, 125);
            EnqueueN(qgF, 125);
        });
        Simulator::Schedule(MilliSeconds(2), [&]() {
            EnqueueN(qgL, 1);
            EnqueueN(qgF, 1);
        });
        // Step 2: send 200 arrivals from nQueued=126 with qW=1.0, Wait=false (bounded O(200), no loop)
        //   Fixed:  dynamic vC/vD (p_b >= 0.5 at qAvg>=150 => p_a=1.0) drops strictly more
        //   Legacy: stale vC=(1-0.1)/150=0.006, vD=-0.8 (p_b=0.1 at 150, 0.28 at 180) drops fewer
        uint32_t dropsL = 0;
        uint32_t dropsF = 0;
        Simulator::Schedule(MilliSeconds(3), [&]() {
            NS_TEST_ASSERT_MSG_EQ_TOL(qgL->GetCurMaxP(), 0.5, 1e-12, "Legacy CurMaxP=0.5");
            NS_TEST_ASSERT_MSG_EQ_TOL(qgF->GetCurMaxP(), 0.5, 1e-12, "Fixed CurMaxP=0.5");
            const uint32_t bL = qgL->GetStats().GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP);
            const uint32_t bF = qgF->GetStats().GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP);
            EnqueueN(qgL, 200);
            EnqueueN(qgF, 200);
            dropsL = qgL->GetStats().GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP) - bL;
            dropsF = qgF->GetStats().GetNDroppedPackets(KredQueueDisc::UNFORCED_DROP) - bF;
        });
        Simulator::Stop(MilliSeconds(4));
        Simulator::Run();
        Simulator::Destroy();
        NS_TEST_ASSERT_MSG_GT(dropsF,
                              dropsL,
                              "A-12 Fixed dynamic vC/vD must drop more than stale Legacy");

        // A-11 part 2: outside zone (below MinTh), Fixed adapts CurMaxP down via InitKred while Legacy stays frozen
        auto qOutL = MakeBasicKred(true, 100.0, 150.0, 200, 1.0, 10.0, -1, 540);
        auto qOutF = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, -1, 540);
        for (auto q : {qOutL, qOutF})
        {
            q->SetAttribute("SomRows", UintegerValue(1));
            q->SetAttribute("SomCols", UintegerValue(1));
            q->SetAttribute("WeightFile", StringValue(fHalf.path));
            q->Initialize();
        }
        Simulator::Schedule(MilliSeconds(1), [&]() {
            EnqueueN(qOutL, 125);
            EnqueueN(qOutF, 125);
        });
        Simulator::Schedule(MilliSeconds(2), [&]() {
            EnqueueN(qOutL, 1); // sets curMaxP=0.5
            EnqueueN(qOutF, 1);
        });
        Simulator::Schedule(MilliSeconds(3), [&]() {
            while (qOutL->Dequeue())
            {
            }
            while (qOutF->Dequeue())
            {
            }
            EnqueueN(qOutL, 2); // below MinTh
            EnqueueN(qOutF, 2);
        });
        Simulator::Stop(MilliSeconds(4));
        Simulator::Run();
        Simulator::Destroy();
        NS_TEST_ASSERT_MSG_EQ_TOL(qOutL->GetCurMaxP(),
                                  0.5,
                                  1e-12,
                                  "A-11 Legacy stays frozen outside zone");
        NS_TEST_ASSERT_MSG_LT(qOutF->GetCurMaxP(),
                              0.5,
                              "A-11 Fixed reduces CurMaxP via InitKred below MinTh");

        // A-16: Same-timestamp t=0 arrivals with Interval=0: Fixed updates, Legacy skips (0 > 0 is false)
        auto qT0L = MakeBasicKred(true, 100.0, 150.0, 200, 1.0, 10.0, 10, 560);
        auto qT0F = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, 10, 560);
        qT0L->Initialize();
        qT0F->Initialize();
        EnqueueN(qT0L, 120);
        EnqueueN(qT0F, 120);
        NS_TEST_ASSERT_MSG_EQ(qT0L->GetTrainCount(), 0, "A-16 Legacy skips t==0 (0 > 0 is false)");
        NS_TEST_ASSERT_MSG_GT(qT0F->GetTrainCount(), 0, "A-16 Fixed updates at t==0");

        // A-16 early stop + A-17 TrainCount never exceeds TrainSteps
        auto qStop = MakeBasicKred(false, 100.0, 150.0, 200, 1.0, 10.0, 5, 580);
        qStop->SetAttribute("EarlyStopWindow", UintegerValue(2));
        qStop->SetAttribute("EarlyStopTolerance", DoubleValue(0.10));
        qStop->Initialize();
        Simulator::Schedule(MilliSeconds(1), [&]() { EnqueueN(qStop, 125); });
        Simulator::Schedule(MilliSeconds(2), [&]() { EnqueueN(qStop, 50); });
        Simulator::Stop(MilliSeconds(3));
        Simulator::Run();
        Simulator::Destroy();
        NS_TEST_ASSERT_MSG_LT_OR_EQ(qStop->GetTrainCount(),
                                    5,
                                    "A-17 TrainCount must never exceed TrainSteps");
        NS_TEST_ASSERT_MSG_EQ(qStop->IsTrainingFinished(),
                              true,
                              "A-16/A-17 Training finished cleanly");
    }
};

// ---------------------------------------------------------------------------
// 10. KredGracefulDegradationTestCase
// ---------------------------------------------------------------------------
class KredGracefulDegradationTestCase : public TestCase
{
  public:
    KredGracefulDegradationTestCase()
        : TestCase("KredQueueDisc graceful fallback on missing, empty, or corrupted weight file")
    {
    }

  private:
    void VerifyFallback(const std::string& path, const std::string& label)
    {
        auto qd = MakeBasicKred(false, 10.0, 20.0, 30, 1.0, 10.0, -1, 600);
        qd->SetAttribute("WeightFile", StringValue(path));
        qd->Initialize();
        NS_TEST_ASSERT_MSG_EQ(qd->IsSomActive(), false, label + ": SOM must fall back inactive");
        NS_TEST_ASSERT_MSG_EQ_TOL(qd->GetCurMaxP(), 0.1, 1e-12, label + ": CurMaxP stays 1/LInterm");
        EnqueueN(qd, 40);
        const auto st = qd->GetStats();
        NS_TEST_ASSERT_MSG_EQ(st.nTotalReceivedPackets,
                              st.nTotalEnqueuedPackets + st.nTotalDroppedPacketsBeforeEnqueue,
                              label + ": conservation intact");
    }

    void DoRun() override
    {
        VerifyFallback("", "empty path");
        VerifyFallback("/tmp/kred_nonexistent_file_987654.txt", "missing file");
        ScopedTempFile bad("corrupt_qd");
        {
            std::ofstream ofs(bad.path);
            ofs << "CORRUPTED DATA 123\n";
        }
        VerifyFallback(bad.path, "corrupted file");
    }
};

// ---------------------------------------------------------------------------
// 11. KredSystemMiniSimTestCase
// ---------------------------------------------------------------------------
class KredSystemMiniSimTestCase : public TestCase
{
  public:
    KredSystemMiniSimTestCase()
        : TestCase("KredQueueDisc end-to-end dumbbell mini-sim: conservation, monotonicity, determinism")
    {
    }

  private:
    struct SimResult
    {
        uint64_t rx{0};
        uint64_t enq{0};
        uint64_t deq{0};
        uint64_t drp{0};
        uint32_t rem{0};
        double finalQAvg{0.0};
    };

    SimResult RunMini(uint32_t nFlows, uint32_t seed, uint32_t run)
    {
        RngSeedManager::SetSeed(seed);
        RngSeedManager::SetRun(run);
        Config::SetDefault("ns3::TcpL4Protocol::SocketType", StringValue("ns3::TcpNewReno"));
        Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(960));

        NodeContainer src;
        src.Create(nFlows);
        NodeContainer dst;
        dst.Create(nFlows);
        NodeContainer core;
        core.Create(2);

        InternetStackHelper stack;
        stack.Install(src);
        stack.Install(dst);
        stack.Install(core);

        Ipv4AddressHelper addr;
        addr.SetBase("10.1.0.0", "255.255.255.252");

        PointToPointHelper coreP2p;
        coreP2p.SetDeviceAttribute("DataRate", StringValue("2Mbps"));
        coreP2p.SetChannelAttribute("Delay", StringValue("10ms"));
        coreP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));
        NetDeviceContainer coreDevs = coreP2p.Install(core);

        KredHelper kh;
        kh.SetAttribute("MaxSize", QueueSizeValue(QueueSize("25p")));
        kh.SetAttribute("MinTh", DoubleValue(8.0));
        kh.SetAttribute("MaxTh", DoubleValue(18.0));
        kh.SetAttribute("QW", DoubleValue(0.01));
        kh.SetAttribute("TrainSteps", IntegerValue(50));
        kh.SetAttribute("Legacy", BooleanValue(false));
        QueueDiscContainer fwd = kh.Install(coreDevs.Get(0));
        KredHelper::AssignStreams(fwd, 900);

        TrafficControlHelper tchFifo;
        tchFifo.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize", QueueSizeValue(QueueSize("25p")));
        tchFifo.Install(coreDevs.Get(1));
        addr.Assign(coreDevs);
        addr.NewNetwork();

        PointToPointHelper accessP2p;
        accessP2p.SetDeviceAttribute("DataRate", StringValue("10Mbps"));
        accessP2p.SetChannelAttribute("Delay", StringValue("1ms"));
        accessP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));

        for (uint32_t i = 0; i < nFlows; ++i)
        {
            NetDeviceContainer sDev = accessP2p.Install(src.Get(i), core.Get(0));
            tchFifo.Install(sDev);
            addr.Assign(sDev);
            addr.NewNetwork();

            NetDeviceContainer dDev = accessP2p.Install(core.Get(1), dst.Get(i));
            tchFifo.Install(dDev);
            Ipv4InterfaceContainer dIf = addr.Assign(dDev);
            addr.NewNetwork();

            PacketSinkHelper sinkH("ns3::TcpSocketFactory",
                                   InetSocketAddress(Ipv4Address::GetAny(), 7000 + i));
            auto sApp = sinkH.Install(dst.Get(i));
            sApp.Start(Seconds(0.0));
            sApp.Stop(Seconds(4.5));

            BulkSendHelper srcH("ns3::TcpSocketFactory",
                                InetSocketAddress(dIf.GetAddress(1), 7000 + i));
            srcH.SetAttribute("MaxBytes", UintegerValue(0));
            auto cApp = srcH.Install(src.Get(i));
            cApp.Start(Seconds(0.0));
            cApp.Stop(Seconds(4.0));
        }

        Ipv4GlobalRoutingHelper::PopulateRoutingTables();
        Simulator::Stop(Seconds(4.5));
        Simulator::Run();

        Ptr<KredQueueDisc> qd = fwd.Get(0)->GetObject<KredQueueDisc>();
        const QueueDisc::Stats st = qd->GetStats();
        SimResult res;
        res.rx = st.nTotalReceivedPackets;
        res.enq = st.nTotalEnqueuedPackets;
        res.deq = st.nTotalDequeuedPackets;
        res.drp = st.nTotalDroppedPacketsBeforeEnqueue;
        res.rem = qd->GetCurrentSize().GetValue();
        res.finalQAvg = qd->GetQAvg();
        Simulator::Destroy();
        return res;
    }

    void DoRun() override
    {
        const SimResult light = RunMini(1, 42, 7);
        const SimResult heavy1 = RunMini(8, 42, 7);
        const SimResult heavy2 = RunMini(8, 42, 7);

        // Conservation
        NS_TEST_ASSERT_MSG_EQ(heavy1.rx,
                              heavy1.enq + heavy1.drp,
                              "Conservation rx == enq + dropped");
        NS_TEST_ASSERT_MSG_EQ(heavy1.enq,
                              heavy1.deq + heavy1.rem,
                              "Conservation enq == deq + remaining");

        // Monotonicity: 8 competing flows produce strictly more drops than 1 flow
        NS_TEST_ASSERT_MSG_GT(heavy1.drp, light.drp, "Heavier load must increase packet drops");

        // Strict determinism
        NS_TEST_ASSERT_MSG_EQ(heavy1.rx, heavy2.rx, "Determinism: rx");
        NS_TEST_ASSERT_MSG_EQ(heavy1.drp, heavy2.drp, "Determinism: drops");
        NS_TEST_ASSERT_MSG_EQ(heavy1.deq, heavy2.deq, "Determinism: deq");
        NS_TEST_ASSERT_MSG_EQ(heavy1.finalQAvg, heavy2.finalQAvg, "Determinism: final QAvg");
    }
};

// ---------------------------------------------------------------------------
// Suite registration
// ---------------------------------------------------------------------------
class KredTestSuite : public TestSuite
{
  public:
    KredTestSuite()
        : TestSuite("kred", Type::UNIT)
    {
        AddTestCase(new SomDeterministicAndScheduleTestCase, Duration::QUICK);
        AddTestCase(new SomConvergence2dTestCase, Duration::QUICK);
        AddTestCase(new SomSerializationTestCase, Duration::QUICK);
        AddTestCase(new SomReproducibilityAndEdgeCasesTestCase, Duration::QUICK);
        AddTestCase(new KredQueueBasicAndFifoTestCase, Duration::QUICK);
        AddTestCase(new KredEwmaAndIdleTestCase, Duration::QUICK);
        AddTestCase(new KredStatisticalDropRateTestCase, Duration::QUICK);
        AddTestCase(new KredAuditLegacyVsFixedPart1TestCase, Duration::QUICK);
        AddTestCase(new KredAuditLegacyVsFixedPart2TestCase, Duration::QUICK);
        AddTestCase(new KredGracefulDegradationTestCase, Duration::QUICK);
        AddTestCase(new KredSystemMiniSimTestCase, Duration::QUICK);
    }
};

static KredTestSuite g_kredTestSuite;
