
using Random
using LinearAlgebra # Required for norm() function
using Plots         # Re-enabled for plotting the result

include("problem2.jl") # Ensure concentGauss is available

"""
Performs K-Nearest Neighbors (K-NN) classification by combining distance 
calculation, neighbor finding, and majority voting into a single function.

Arguments:
- x_new: The new point to classify (Vector{Float64}).
- X: The dataset (Vector{Vector{Float64}}).
- labels: The full label vector (t) for the dataset.
- K: The number of nearest neighbors to consider.

Returns:
- The predicted label (y::Float64), which is either 1.0 or -1.0.
"""
function predict_k_nn(x_new::Vector{Float64}, X::Vector{Vector{Float64}}, labels::Vector{Float64}, K::Integer)

    N = length(X)

    # --- STEP 1: Compute the squared Euclidean distances (d_n = ||x_new - x_n||^2) ---
    distances_sq = Vector{Float64}(undef, N)
    for n in 1:N
        x_n = X[n]
        difference_vector = x_new .- x_n # Element-wise subtraction
        # The norm(...) calculates the length (magnitude) of the difference_vector
        # squaring it gives you the squared distance.
        distances_sq[n] = norm(difference_vector)^2
    end

    # --- STEP 2: Compute set I containing indices for the K smallest distances ---
    # partialsortperm is used to efficiently get the indices of the K smallest elements.
    # Instead of fully sorting the entire distances_sq array,
    # it only finds the indices (the positions/names) 
    # of the elements that would end up in the first K spots if the array were sorted.
    nearest_indices = partialsortperm(distances_sq, 1:K)

    # --- STEP 3: Determine y as the majority across t_i , i ∈ I ---

    # Get the labels of the K nearest neighbors
    nearest_labels = labels[nearest_indices]

    # Sum the labels (+1.0 and -1.0). The sign determines the majority.
    sum_of_votes = sum(nearest_labels)

    # Determine the final classification (y)
    if sum_of_votes > 0
        return 1.0 # Majority is Class C1 (t=+1)
    else
        # Handles majority vote for -1.0 OR a tie (sum_of_votes == 0).
        return -1.0
    end
end


