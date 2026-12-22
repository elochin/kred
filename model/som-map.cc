/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "som-map.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace kred
{

namespace
{

constexpr const char* MAGIC_V1 = "KRED_SOM_V1";

bool
AllFinite(const std::vector<double>& v)
{
    for (double x : v)
    {
        if (!std::isfinite(x))
        {
            return false;
        }
    }
    return true;
}

} // namespace

SomMap::SomMap(std::size_t rows, std::size_t cols, std::size_t inputDim, std::size_t outputDim)
    : m_rows(rows),
      m_cols(cols),
      m_units(rows * cols),
      m_inputDim(inputDim),
      m_outputDim(outputDim)
{
    if (m_rows == 0 || m_cols == 0 || m_inputDim == 0 || m_outputDim == 0)
    {
        throw std::invalid_argument("SomMap dimensions must all be strictly positive");
    }
    m_inWeights.assign(m_units * m_inputDim, 0.0);
    m_outWeights.assign(m_units * m_outputDim, 0.0);
    m_stepSize.assign(m_units, 1.0);
    m_dScoreMean.assign(m_units, 0.0);
}

void
SomMap::InitializeWeights(double inLow,
                          double inHigh,
                          double outInit,
                          const UniformRng& uniformRng)
{
    if (inLow > inHigh)
    {
        std::swap(inLow, inHigh);
    }
    for (std::size_t i = 0; i < m_units; ++i)
    {
        for (std::size_t d = 0; d < m_inputDim; ++d)
        {
            m_inWeights[i * m_inputDim + d] = uniformRng ? uniformRng(inLow, inHigh) : inLow;
        }
        for (std::size_t d = 0; d < m_outputDim; ++d)
        {
            m_outWeights[i * m_outputDim + d] = outInit;
        }
        m_stepSize[i] = 1.0;
        m_dScoreMean[i] = 0.0;
    }
}

SomPrediction
SomMap::Predict(const std::vector<double>& input) const
{
    SomPrediction pred;
    if (input.size() != m_inputDim || !AllFinite(input))
    {
        pred.valid = false;
        return pred;
    }

    double minDistSq = std::numeric_limits<double>::infinity();
    bool found = false;
    std::size_t winner = 0;

    for (std::size_t i = 0; i < m_units; ++i)
    {
        double distSq = 0.0;
        const std::size_t base = i * m_inputDim;
        for (std::size_t d = 0; d < m_inputDim; ++d)
        {
            const double diff = input[d] - m_inWeights[base + d];
            distSq += diff * diff;
        }
        if (std::isfinite(distSq) && distSq < minDistSq)
        {
            minDistSq = distSq;
            winner = i;
            found = true;
        }
    }

    if (!found)
    {
        pred.valid = false;
        return pred;
    }

    pred.winner = winner;
    pred.distance = std::sqrt(minDistSq);
    pred.output.resize(m_outputDim);
    const std::size_t outBase = winner * m_outputDim;
    for (std::size_t d = 0; d < m_outputDim; ++d)
    {
        pred.output[d] = m_outWeights[outBase + d];
    }
    pred.valid = true;
    return pred;
}

double
SomMap::Neighborhood(std::size_t unitIdx, std::size_t winnerIdx, double sigma) const
{
    if (unitIdx >= m_units || winnerIdx >= m_units)
    {
        return 0.0;
    }
    if (!std::isfinite(sigma) || sigma <= 0.0)
    {
        return (unitIdx == winnerIdx) ? 1.0 : 0.0;
    }

    const auto iRow = static_cast<int64_t>(unitIdx / m_cols);
    const auto iCol = static_cast<int64_t>(unitIdx % m_cols);
    const auto wRow = static_cast<int64_t>(winnerIdx / m_cols);
    const auto wCol = static_cast<int64_t>(winnerIdx % m_cols);

    const double dr = static_cast<double>(iRow - wRow);
    const double dc = static_cast<double>(iCol - wCol);
    const double distSq = dr * dr + dc * dc;
    return std::exp(-distSq / (2.0 * sigma * sigma));
}

bool
SomMap::TrainStep(const std::vector<double>& input,
                  const std::vector<double>& target,
                  std::size_t winnerIdx,
                  double alpha,
                  double alphaOut,
                  double alphaStep,
                  double sigma)
{
    if (winnerIdx >= m_units || input.size() != m_inputDim || target.size() != m_outputDim)
    {
        return false;
    }
    if (!AllFinite(input) || !AllFinite(target))
    {
        return false;
    }
    if (!std::isfinite(alpha) || !std::isfinite(alphaOut) || !std::isfinite(alphaStep))
    {
        return false;
    }

    for (std::size_t i = 0; i < m_units; ++i)
    {
        // Cache neighborhood factor once per unit (fixes audit finding A-17)
        const double lambda = Neighborhood(i, winnerIdx, sigma);

        const std::size_t inBase = i * m_inputDim;
        for (std::size_t d = 0; d < m_inputDim; ++d)
        {
            m_inWeights[inBase + d] += alpha * lambda * (input[d] - m_inWeights[inBase + d]);
        }

        m_stepSize[i] += alphaStep * lambda * (-m_stepSize[i]);

        const std::size_t outBase = i * m_outputDim;
        for (std::size_t d = 0; d < m_outputDim; ++d)
        {
            m_outWeights[outBase + d] +=
                alphaOut * lambda * (target[d] - m_outWeights[outBase + d]);
        }
    }
    return true;
}

double
SomMap::ComputeQuantizationError(const std::vector<std::vector<double>>& samples) const
{
    double sum = 0.0;
    std::size_t validCount = 0;
    for (const auto& s : samples)
    {
        const SomPrediction p = Predict(s);
        if (p.valid)
        {
            sum += p.distance;
            ++validCount;
        }
    }
    if (validCount == 0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return sum / static_cast<double>(validCount);
}

double
SomMap::ComputeTopographicError(const std::vector<std::vector<double>>& samples,
                                bool eightNeighbors) const
{
    if (m_units < 2)
    {
        return 0.0;
    }

    std::size_t errors = 0;
    std::size_t validCount = 0;

    for (const auto& s : samples)
    {
        if (s.size() != m_inputDim || !AllFinite(s))
        {
            continue;
        }
        double d1 = std::numeric_limits<double>::infinity();
        double d2 = std::numeric_limits<double>::infinity();
        std::size_t bmu1 = 0;
        std::size_t bmu2 = 1;
        bool found = false;

        for (std::size_t i = 0; i < m_units; ++i)
        {
            double distSq = 0.0;
            const std::size_t base = i * m_inputDim;
            for (std::size_t d = 0; d < m_inputDim; ++d)
            {
                const double diff = s[d] - m_inWeights[base + d];
                distSq += diff * diff;
            }
            if (!std::isfinite(distSq))
            {
                continue;
            }
            if (distSq < d1)
            {
                d2 = d1;
                bmu2 = bmu1;
                d1 = distSq;
                bmu1 = i;
                found = true;
            }
            else if (distSq < d2)
            {
                d2 = distSq;
                bmu2 = i;
            }
        }

        if (!found)
        {
            continue;
        }

        ++validCount;
        const auto r1 = static_cast<int64_t>(bmu1 / m_cols);
        const auto c1 = static_cast<int64_t>(bmu1 % m_cols);
        const auto r2 = static_cast<int64_t>(bmu2 / m_cols);
        const auto c2 = static_cast<int64_t>(bmu2 % m_cols);
        const int64_t dr = std::llabs(r1 - r2);
        const int64_t dc = std::llabs(c1 - c2);

        const bool adjacent = eightNeighbors ? (dr <= 1 && dc <= 1) : ((dr + dc) <= 1);
        if (!adjacent)
        {
            ++errors;
        }
    }

    if (validCount == 0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return static_cast<double>(errors) / static_cast<double>(validCount);
}

bool
SomMap::SaveToFile(const std::string& path, const SomMetadata& meta, std::string* errMsg) const
{
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open())
    {
        if (errMsg)
        {
            *errMsg = "Cannot open file for writing: " + path;
        }
        return false;
    }

    ofs << std::setprecision(17);
    ofs << MAGIC_V1 << '\n';
    ofs << "rows " << m_rows << '\n';
    ofs << "cols " << m_cols << '\n';
    ofs << "input_dim " << m_inputDim << '\n';
    ofs << "output_dim " << m_outputDim << '\n';
    ofs << "seed " << meta.seed << '\n';
    ofs << "run " << meta.run << '\n';
    ofs << "legacy " << (meta.legacy ? 1 : 0) << '\n';
    ofs << "min_th " << meta.minTh << '\n';
    ofs << "max_th " << meta.maxTh << '\n';
    ofs << "train_steps " << meta.trainSteps << '\n';
    ofs << "data\n";

    for (std::size_t r = 0; r < m_rows; ++r)
    {
        for (std::size_t c = 0; c < m_cols; ++c)
        {
            const std::size_t i = Index(r, c);
            const std::size_t inBase = i * m_inputDim;
            for (std::size_t d = 0; d < m_inputDim; ++d)
            {
                ofs << m_inWeights[inBase + d] << ' ';
            }
            const std::size_t outBase = i * m_outputDim;
            for (std::size_t d = 0; d < m_outputDim; ++d)
            {
                ofs << m_outWeights[outBase + d] << ' ';
            }
            ofs << m_stepSize[i] << ' ' << m_dScoreMean[i] << '\n';
        }
    }

    if (!ofs.good())
    {
        if (errMsg)
        {
            *errMsg = "Write error while saving SOM weights to: " + path;
        }
        return false;
    }
    return true;
}

bool
SomMap::LoadFromFile(const std::string& path, SomMetadata* outMeta, std::string* errMsg)
{
    std::ifstream ifs(path);
    if (!ifs.is_open())
    {
        if (errMsg)
        {
            *errMsg = "Cannot open SOM weight file: " + path;
        }
        return false;
    }

    std::string firstToken;
    if (!(ifs >> firstToken))
    {
        if (errMsg)
        {
            *errMsg = "Empty SOM weight file: " + path;
        }
        return false;
    }

    if (firstToken == MAGIC_V1)
    {
        SomMetadata meta{};
        meta.rows = 0;
        meta.cols = 0;
        meta.inputDim = 0;
        meta.outputDim = 0;

        bool sawData = false;
        std::string key;
        while (ifs >> key)
        {
            if (key == "data")
            {
                sawData = true;
                break;
            }
            if (key == "rows")
            {
                if (!(ifs >> meta.rows))
                {
                    break;
                }
            }
            else if (key == "cols")
            {
                if (!(ifs >> meta.cols))
                {
                    break;
                }
            }
            else if (key == "input_dim")
            {
                if (!(ifs >> meta.inputDim))
                {
                    break;
                }
            }
            else if (key == "output_dim")
            {
                if (!(ifs >> meta.outputDim))
                {
                    break;
                }
            }
            else if (key == "seed")
            {
                if (!(ifs >> meta.seed))
                {
                    break;
                }
            }
            else if (key == "run")
            {
                if (!(ifs >> meta.run))
                {
                    break;
                }
            }
            else if (key == "legacy")
            {
                int leg = 0;
                if (!(ifs >> leg))
                {
                    break;
                }
                meta.legacy = (leg != 0);
            }
            else if (key == "min_th")
            {
                if (!(ifs >> meta.minTh))
                {
                    break;
                }
            }
            else if (key == "max_th")
            {
                if (!(ifs >> meta.maxTh))
                {
                    break;
                }
            }
            else if (key == "train_steps")
            {
                if (!(ifs >> meta.trainSteps))
                {
                    break;
                }
            }
            else
            {
                if (errMsg)
                {
                    *errMsg = "Unknown header key in KRED_SOM_V1 file: " + key;
                }
                return false;
            }
        }

        if (!sawData || meta.rows == 0 || meta.cols == 0 || meta.inputDim == 0 ||
            meta.outputDim == 0)
        {
            if (errMsg)
            {
                *errMsg = "Invalid or incomplete KRED_SOM_V1 header in: " + path;
            }
            return false;
        }
        if (meta.rows != m_rows || meta.cols != m_cols || meta.inputDim != m_inputDim ||
            meta.outputDim != m_outputDim)
        {
            if (errMsg)
            {
                std::ostringstream oss;
                oss << "Dimension mismatch in " << path << ": got " << meta.rows << "x"
                    << meta.cols << " (" << meta.inputDim << "->" << meta.outputDim
                    << "), expected " << m_rows << "x" << m_cols << " (" << m_inputDim << "->"
                    << m_outputDim << ")";
                *errMsg = oss.str();
            }
            return false;
        }

        std::vector<double> newIn(m_units * m_inputDim, 0.0);
        std::vector<double> newOut(m_units * m_outputDim, 0.0);
        std::vector<double> newStep(m_units, 1.0);
        std::vector<double> newScore(m_units, 0.0);

        for (std::size_t i = 0; i < m_units; ++i)
        {
            for (std::size_t d = 0; d < m_inputDim; ++d)
            {
                double val = 0.0;
                if (!(ifs >> val) || !std::isfinite(val))
                {
                    if (errMsg)
                    {
                        *errMsg = "Corrupted or truncated input weight in: " + path;
                    }
                    return false;
                }
                newIn[i * m_inputDim + d] = val;
            }
            for (std::size_t d = 0; d < m_outputDim; ++d)
            {
                double val = 0.0;
                if (!(ifs >> val) || !std::isfinite(val))
                {
                    if (errMsg)
                    {
                        *errMsg = "Corrupted or truncated output weight in: " + path;
                    }
                    return false;
                }
                newOut[i * m_outputDim + d] = val;
            }
            double stepVal = 0.0;
            double scoreVal = 0.0;
            if (!(ifs >> stepVal >> scoreVal) || !std::isfinite(stepVal) ||
                !std::isfinite(scoreVal))
            {
                if (errMsg)
                {
                    *errMsg = "Corrupted or truncated unit state in: " + path;
                }
                return false;
            }
            newStep[i] = stepVal;
            newScore[i] = scoreVal;
        }

        std::string extra;
        if (ifs >> extra)
        {
            if (errMsg)
            {
                *errMsg = "Unexpected trailing data in KRED_SOM_V1 file: " + path;
            }
            return false;
        }

        m_inWeights = std::move(newIn);
        m_outWeights = std::move(newOut);
        m_stepSize = std::move(newStep);
        m_dScoreMean = std::move(newScore);
        if (outMeta)
        {
            *outMeta = meta;
        }
        return true;
    }

    // Legacy compatibility format: flat ns-2 net-dump.txt (rows*cols*3 doubles, 2 inputs + 1 out)
    if (m_inputDim != 2 || m_outputDim != 1)
    {
        if (errMsg)
        {
            *errMsg = "Legacy flat dump format only supported for 2->1 SOMs";
        }
        return false;
    }

    std::vector<double> vals;
    vals.reserve(m_units * 3);
    try
    {
        std::size_t parsed = 0;
        const double v0 = std::stod(firstToken, &parsed);
        if (parsed != firstToken.size() || !std::isfinite(v0))
        {
            if (errMsg)
            {
                *errMsg = "Invalid header/token in SOM weight file: " + path;
            }
            return false;
        }
        vals.push_back(v0);
    }
    catch (const std::exception&)
    {
        if (errMsg)
        {
            *errMsg = "Invalid header/token in SOM weight file: " + path;
        }
        return false;
    }

    double v = 0.0;
    while (ifs >> v)
    {
        if (!std::isfinite(v))
        {
            if (errMsg)
            {
                *errMsg = "Non-finite value in legacy SOM weight file: " + path;
            }
            return false;
        }
        vals.push_back(v);
        if (vals.size() > m_units * 3)
        {
            if (errMsg)
            {
                *errMsg = "Unexpected extra values in legacy SOM weight file: " + path;
            }
            return false;
        }
    }

    if (!ifs.eof() || vals.size() != m_units * 3)
    {
        if (errMsg)
        {
            std::ostringstream oss;
            oss << "Legacy SOM dump size mismatch in " << path << ": got " << vals.size()
                << " finite floats, expected " << (m_units * 3);
            *errMsg = oss.str();
        }
        return false;
    }

    for (std::size_t i = 0; i < m_units; ++i)
    {
        m_inWeights[i * 2] = vals[i * 3];
        m_inWeights[i * 2 + 1] = vals[i * 3 + 1];
        m_outWeights[i] = vals[i * 3 + 2];
        m_stepSize[i] = 1.0;
        m_dScoreMean[i] = 0.0;
    }
    if (outMeta)
    {
        outMeta->rows = m_rows;
        outMeta->cols = m_cols;
        outMeta->inputDim = m_inputDim;
        outMeta->outputDim = m_outputDim;
        outMeta->legacy = true;
    }
    return true;
}

std::size_t
SomMap::GetRows() const
{
    return m_rows;
}

std::size_t
SomMap::GetCols() const
{
    return m_cols;
}

std::size_t
SomMap::GetUnits() const
{
    return m_units;
}

std::size_t
SomMap::GetInputDim() const
{
    return m_inputDim;
}

std::size_t
SomMap::GetOutputDim() const
{
    return m_outputDim;
}

std::size_t
SomMap::Index(std::size_t row, std::size_t col) const
{
    return row * m_cols + col;
}

double
SomMap::GetInputWeight(std::size_t unitIdx, std::size_t dim) const
{
    return m_inWeights.at(unitIdx * m_inputDim + dim);
}

void
SomMap::SetInputWeight(std::size_t unitIdx, std::size_t dim, double value)
{
    m_inWeights.at(unitIdx * m_inputDim + dim) = value;
}

double
SomMap::GetOutputWeight(std::size_t unitIdx, std::size_t dim) const
{
    return m_outWeights.at(unitIdx * m_outputDim + dim);
}

void
SomMap::SetOutputWeight(std::size_t unitIdx, std::size_t dim, double value)
{
    m_outWeights.at(unitIdx * m_outputDim + dim) = value;
}

double
SomMap::GetStepSize(std::size_t unitIdx) const
{
    return m_stepSize.at(unitIdx);
}

void
SomMap::SetStepSize(std::size_t unitIdx, double value)
{
    m_stepSize.at(unitIdx) = value;
}

double
SomMap::GetDScoreMean(std::size_t unitIdx) const
{
    return m_dScoreMean.at(unitIdx);
}

void
SomMap::SetDScoreMean(std::size_t unitIdx, double value)
{
    m_dScoreMean.at(unitIdx) = value;
}

double
SomMap::ComputeAlpha(int64_t step, int64_t totalSteps)
{
    if (totalSteps <= 0)
    {
        return 0.005;
    }
    const double ratio = std::min(1.0, std::max(0.0, static_cast<double>(step) / totalSteps));
    return 0.5 * std::pow(0.01, ratio);
}

double
SomMap::ComputeSigma(int64_t step, int64_t totalSteps)
{
    if (totalSteps <= 0)
    {
        return 1.2;
    }
    const double ratio = std::min(1.0, std::max(0.0, static_cast<double>(step) / totalSteps));
    return 6.0 * std::pow(0.2, ratio);
}

} // namespace kred
