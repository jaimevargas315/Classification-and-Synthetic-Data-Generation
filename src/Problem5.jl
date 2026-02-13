
function myOneHot(labels::Vector)
    U = unique(labels)
    N=length(labels)
    oneHotLabels = zeros(length(labels), length(U))
    for n in 1:N
        # Find the index of the current label (labels[n]) within the unique classes (U)
        # We need a way to find this index. findfirst is efficient.
        c = findfirst(isequal(labels[n]), U)
        
        # Set the corresponding column (c) for the current row (n) to 1.0
        oneHotLabels[n, c] = 1.0
    end
    return oneHotLabels::Matrix, U::Vector
end


function invOneHot(oneHotLabels::Matrix, U::Vector)
    N = size(oneHotLabels, 1)
    labels = Vector{eltype(U)}(undef, N)

    # Iterate through each row (n) of the one-hot matrix
    for n in 1:N
        # argmax returns the index of the maximum value (which is 1) in the row. 
        # This index (c) is the column number, which corresponds to the index in U.
        c = argmax(oneHotLabels[n, :])
        
        # Use the column index (c) to look up the actual label in U
        labels[n] = U[c]
    end
    return labels::Vector
end
