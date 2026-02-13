using LinearAlgebra
include("../src/Problem5.jl")

function LSclassify_fit(𝐱::Vector{Vector{Float64}},𝐭::Vector{Float64})

    N = length(𝐱)
    F = length(𝐱[1])

    Xtilde = zeros(N, F + 1)    # Set the first column to 1.0 for the bias term (x_0 = 1)
    Xtilde[:, 1] .= 1.0

    # Copy the features from the input vector of vectors (𝐱) 
    # into the remaining columns of Xtilde (from index 2 to end)
    for n in 1:N
        Xtilde[n, 2:end] = 𝐱[n]'
    end
    # One-Hot Encode the Target Labels (T)
    T,U = myOneHot(𝐭)
    # Wtilde=(Xtilde^T Xtilde)^−1 Xtilde^T T
    
    # Define A and b
    A = Xtilde' * Xtilde
    b = Xtilde' * T
    # Solve the Normal Equation for Wtilde (W = (Xtilde^T Xtilde)⁻¹ Xtilde^T T)
    # This uses the stable backslash operator (A \ B) to solve A * W = B.
    Wtilde = A \ b
    return Matrix{Float64}(Wtilde)
end


function LSclassify_eval(𝐱new::Vector{Vector{Float64}},Wtilde::Matrix{Float64})

    N_new = length(𝐱new)
    if N_new == 0
        return Matrix{Float64}(undef, 0, size(Wtilde, 2))
    end
    F = length(𝐱new[1])

    Xtilde = zeros(N_new, F + 1)
    # Set the first column to 1.0 for the bias term
    Xtilde[:, 1] .= 1.0

    # Copy the features from the input vector of vectors (𝐱new)
    for n in 1:N_new
        Xtilde[n, 2:end] = 𝐱new[n]'
    end

    y = Xtilde * Wtilde
    return y::Matrix{Float64}
end

function circGauss(N::Integer,μ::Vector{Float64},σ²::Float64)
    
    dimension = length(μ)

    #  Input Validation and Parameter Calculation
    if σ² < 0
        error("Variance (sigma^2) must be non-negative.")
    end

    # The standard deviation (sigma) is the scaling factor for N(0, 1) samples.
    std_dev = sqrt(σ²)

    # Generate Zero-Mean Samples (Standard Normal N(0, 1))
    W = randn(dimension, N)
    
    # Scale and Shift
    X_zero_mean = std_dev .* W
    X_matrix = X_zero_mean .+ μ

    X = Vector{Vector{Float64}}(undef, N)
    
    for n in 1:N
        # X_matrix[:, n] extracts the n-th sample vector (column)
        X[n] = X_matrix[:, n] 
    end

    return X::Vector{Vector{Float64}} 
end
