/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Standalone Kohonen Self-Organizing Map (SOM) core.
 * Adapted from Karsten Kutza's 1996 pole-balancing SOM and E. Lochin's
 * Kohonen-RED (KRED) ns-2 implementation, with audit fixes (see doc/kred.md).
 *
 * Pure C++23 with no dependency on ns-3 and no global mutable state.
 */

#ifndef KRED_SOM_MAP_H
#define KRED_SOM_MAP_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace kred
{

/**
 * @brief Metadata stored in versioned KRED_SOM_V1 weight files.
 */
struct SomMetadata
{
    std::size_t rows{25};
    std::size_t cols{25};
    std::size_t inputDim{2};
    std::size_t outputDim{1};
    uint32_t seed{0};
    uint32_t run{0};
    bool legacy{false};
    double minTh{100.0};
    double maxTh{150.0};
    int64_t trainSteps{0};
};

/**
 * @brief Result of a forward pass through the SOM.
 */
struct SomPrediction
{
    std::size_t winner{0};      //!< Index of Best Matching Unit (BMU)
    double distance{0.0};       //!< Euclidean distance to BMU
    std::vector<double> output; //!< Output weights associated with BMU
    bool valid{false};          //!< False if input contained NaN/Inf or size mismatch
};

/**
 * @brief 2D rectangular Kohonen Self-Organizing Map with a reinforcement output layer.
 *
 * Uses row-major indexing `r * cols + c` everywhere (fixes audit finding A-03),
 * owns all storage via RAII `std::vector` (fixes A-05), validates finite inputs
 * and neighborhood width (fixes A-13, A-14), caches neighborhood factors across
 * input dimensions (fixes A-17), and supports versioned ASCII serialization with
 * full validation (fixes A-04).
 */
class SomMap
{
  public:
    /// Uniform RNG callback returning a sample in [low, high].
    using UniformRng = std::function<double(double, double)>;

    /**
     * @brief Construct a SOM with given dimensions.
     * @param rows Number of rows on the 2D Kohonen grid (must be >= 1).
     * @param cols Number of columns on the 2D Kohonen grid (must be >= 1).
     * @param inputDim Dimension of each input vector (must be >= 1).
     * @param outputDim Dimension of each output vector (must be >= 1).
     */
    SomMap(std::size_t rows = 25,
           std::size_t cols = 25,
           std::size_t inputDim = 2,
           std::size_t outputDim = 1);

    /**
     * @brief Reset and randomly initialize input weights and output weights.
     * @param inLow Lower bound for input weights.
     * @param inHigh Upper bound for input weights.
     * @param outInit Initial value for all output weights.
     * @param uniformRng Injected uniform RNG callback.
     */
    void InitializeWeights(double inLow,
                           double inHigh,
                           double outInit,
                           const UniformRng& uniformRng);

    /**
     * @brief Propagate an input vector and find the Best Matching Unit (BMU).
     * @param input Input vector of size `inputDim`.
     * @return Prediction containing winner index, distance, output vector, and validity flag.
     */
    SomPrediction Predict(const std::vector<double>& input) const;

    /**
     * @brief Compute Gaussian neighborhood value h(unitIdx, winnerIdx, sigma).
     * @param unitIdx Candidate neuron index.
     * @param winnerIdx Winner neuron index.
     * @param sigma Neighborhood radius. If <= 0 or non-finite, returns 1 iff unitIdx == winnerIdx.
     * @return Neighborhood weight in [0, 1].
     */
    double Neighborhood(std::size_t unitIdx, std::size_t winnerIdx, double sigma) const;

    /**
     * @brief Perform one SOM update for input, output target, and exploration step size.
     * @param input Input vector of size `inputDim`.
     * @param target Target output vector of size `outputDim`.
     * @param winnerIdx Precomputed BMU index.
     * @param alpha Learning rate for input weights.
     * @param alphaOut Learning rate for output weights.
     * @param alphaStep Decay rate for exploration step sizes.
     * @param sigma Gaussian neighborhood radius.
     * @return true if update was applied, false if inputs were invalid.
     */
    bool TrainStep(const std::vector<double>& input,
                   const std::vector<double>& target,
                   std::size_t winnerIdx,
                   double alpha,
                   double alphaOut,
                   double alphaStep,
                   double sigma);

    /**
     * @brief Compute average Euclidean quantization error (QE) over a set of samples.
     * @param samples Vector of input vectors (each of size `inputDim`).
     * @return Mean distance to BMU, or NaN if no valid samples are supplied.
     */
    double ComputeQuantizationError(const std::vector<std::vector<double>>& samples) const;

    /**
     * @brief Compute topographic error (TE): fraction of samples whose 1st and 2nd BMUs are not
     *        grid neighbors.
     * @param samples Vector of input vectors (each of size `inputDim`).
     * @param eightNeighbors If true use Chebyshev distance <= 1 (8-neighborhood), else Manhattan
     *                       distance <= 1 (4-neighborhood).
     * @return Topographic error in [0, 1], or 0.0 if map has fewer than 2 units, or NaN if no
     *         valid samples.
     */
    double ComputeTopographicError(const std::vector<std::vector<double>>& samples,
                                   bool eightNeighbors = false) const;

    /**
     * @brief Save weights and metadata in versioned KRED_SOM_V1 ASCII format.
     * @param path Destination file path.
     * @param meta Metadata header to write.
     * @param errMsg Optional output string receiving an error description on failure.
     * @return true on success.
     */
    bool SaveToFile(const std::string& path,
                    const SomMetadata& meta,
                    std::string* errMsg = nullptr) const;

    /**
     * @brief Load weights from a KRED_SOM_V1 file or a legacy flat ns-2 dump (rows*cols*3).
     *
     * Loading is atomic: on failure, the existing map state is left unchanged.
     *
     * @param path Source file path.
     * @param outMeta Optional metadata populated from file header (or inferred for legacy dumps).
     * @param errMsg Optional output string receiving an error description on failure.
     * @return true on success.
     */
    bool LoadFromFile(const std::string& path,
                      SomMetadata* outMeta = nullptr,
                      std::string* errMsg = nullptr);

    /// @name Dimensions and element accessors
    /// @{
    std::size_t GetRows() const;
    std::size_t GetCols() const;
    std::size_t GetUnits() const;
    std::size_t GetInputDim() const;
    std::size_t GetOutputDim() const;

    /**
     * @brief Linear row-major index for grid coordinate (row, col).
     * @return row * cols + col.
     */
    std::size_t Index(std::size_t row, std::size_t col) const;

    double GetInputWeight(std::size_t unitIdx, std::size_t dim) const;
    void SetInputWeight(std::size_t unitIdx, std::size_t dim, double value);

    double GetOutputWeight(std::size_t unitIdx, std::size_t dim) const;
    void SetOutputWeight(std::size_t unitIdx, std::size_t dim, double value);

    double GetStepSize(std::size_t unitIdx) const;
    void SetStepSize(std::size_t unitIdx, double value);

    double GetDScoreMean(std::size_t unitIdx) const;
    void SetDScoreMean(std::size_t unitIdx, double value);
    /// @}

    /// @name Learning-schedule helpers matching Karsten Kutza's SOM / KRED
    /// @{
    static double ComputeAlpha(int64_t step, int64_t totalSteps);
    static double ComputeSigma(int64_t step, int64_t totalSteps);
    /// @}

  private:
    std::size_t m_rows;
    std::size_t m_cols;
    std::size_t m_units;
    std::size_t m_inputDim;
    std::size_t m_outputDim;

    std::vector<double> m_inWeights;  //!< Size m_units * m_inputDim (unit-major)
    std::vector<double> m_outWeights; //!< Size m_units * m_outputDim (unit-major)
    std::vector<double> m_stepSize;   //!< Size m_units
    std::vector<double> m_dScoreMean; //!< Size m_units
};

} // namespace kred

#endif // KRED_SOM_MAP_H
