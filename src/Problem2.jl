function concentGauss(N::Integer; σ²₁=0.5, r=2.0, σ²₂=0.25)

    # Ensure N is even
    N_half = N ÷ 2

    # Calculate standard deviations (σ = sqrt(variance))
    σ₁ = sqrt(σ²₁)
    σ₂ = sqrt(σ²₂)

    # --- 1. Define A (Interior Gaussian Cluster) ---
    # Standard 2D Gaussian centered at [0, 0] with standard deviation σ₁

    # randn() generates standard normal (μ=0, σ=1). We scale it by σ₁
    X_A = σ₁ .* randn(N_half)
    Y_A = σ₁ .* randn(N_half)

    # Combine into a temporary Matrix (N_half x 2)
    A_matrix = [X_A Y_A]

    # --- 2. Define B (Exterior Gaussian Cluster) ---

    # Draw R₂ from a normal distribution centered at r with standard deviation σ₂
    # R₂ = r + σ₂ * randn()
    R₂ = r .+ (σ₂ .* randn(N_half))

    # Draw θ₂ from the uniform interval [0, 2π]
    θ₂ = 2 * π .* rand(N_half)

    # Form Cartesian X₂ and Y₂ from the polar R₂ and θ₂
    X₂ = R₂ .* cos.(θ₂)
    Y₂ = R₂ .* sin.(θ₂)

    # Combine into a temporary Matrix (N_half x 2)
    B_matrix = [X₂ Y₂]

    # --- 4. X = [A; B] - Vertically concatenate the two clusters ---
    X_matrix = vcat(A_matrix, B_matrix)

    # Convert the (N x 2) matrix into a Vector of Vectors
    X_final = [X_matrix[i, :] for i in 1:N]

    # --- 5. label = [ones(N/2); -1*ones(N/2)] ---
    label = vcat(ones(N_half), -ones(N_half))

    return X_final::Vector{Vector{Float64}}, label::Vector{Float64}
end