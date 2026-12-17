function Ind = knn(X, k)
    Ind0=knnsearch(X, X, 'K', k+1, "Distance", "euclidean", "SortIndices", true);
    n=size(X,1);
    Ind=zeros(n, k);
    for i=1:n
        row=Ind0(i, :);
        row(row==i)=[];
        Ind(i, :)=row(1:k);
    end
end

