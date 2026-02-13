using Random
using LinearAlgebra # Required for basic matrix operations
using Plots         # For visualization

"""
Single Gaussian, Quadrant-Labeled (XOR Classification)

Generates a single Gaussian dataset centered at (0,0) and classifies
points based on the quadrant they fall into.

Arguments:
- N: Total number of points to generate.
- σ²: Variance for the single Gaussian distribution. Default 1.0.

Returns:
- X: Data points as a Vector of 2-element Float64 Vectors (Vector{Vector{Float64}}).
- label: Label vector (1.0 for Q1/Q3, -1.0 for Q2/Q4).
"""
function GaussX(N::Integer; σ²=1.0)

    N_half = N ÷ 2
    σ = sqrt(σ²)

    # --- 1. Generate Class C1 (t=+1): Points forced into Q1 and Q3 ---
    # C1 condition: (x >= 0.0 && y >= 0.0) || (x < 0.0 && y < 0.0)

    R1 = Vector{Float64}[] # R1 holds the collected points for Class 1 (Q1/Q3)
    while length(R1) < N_half
        # Draw candidate (x, y) from a Gaussian distribution centered at zero, scaled by σ.
        x = σ * randn()
        y = σ * randn()

        # NOTE: This Cartesian check replaces the explicit definition of θ₁'s angular range.
        # It forces the point into Quadrants 1 or 3.
        if (x >= 0.0 && y >= 0.0) || (x < 0.0 && y < 0.0)
            push!(R1, [x, y])
        end
    end

    # --- 2. Generate Class C2 (t=-1): Points forced into Q2 and Q4 ---
    # C2 condition: (x < 0.0 && y >= 0.0) || (x >= 0.0 && y < 0.0)

    R2 = Vector{Float64}[] # R2 holds the collected points for Class 2 (Q2/Q4)
    while length(R2) < N_half
        # Draw candidate (x, y) from a Gaussian distribution centered at zero, scaled by σ.
        x = σ * randn()
        y = σ * randn()

        # NOTE: This Cartesian check replaces the explicit definition of θ₂'s angular range.
        # It forces the point into Quadrants 2 or 4.
        if (x < 0.0 && y >= 0.0) || (x >= 0.0 && y < 0.0)
            push!(R2, [x, y])
        end
    end

    # --- 3. Combine Data and Labels ---

    # Concatenate the two sets (R1 and R2)
    X_final = vcat(R1, R2)

    # Assign labels: +1.0 for R1 (first half), -1.0 for R2 (second half)
    label = vcat(ones(N_half), fill(-1.0, N_half))

    return X_final::Vector{Vector{Float64}}, label::Vector{Float64}
end