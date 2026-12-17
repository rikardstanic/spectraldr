function G = getgraph(Ind, k, angles)

if angles==1
    blk=k+nchoosek(k, 2);
elseif angles==0
    blk=k;
else
    error("Unsupported value %d of the 'angles' parameter!", angles)
end

n=size(Ind, 1);
row=zeros(n*blk, 1);
col=zeros(n*blk, 1);

for i=1:n
    j=0;
    for l=1:k
        i2=Ind(i, l);
        if i>i2
            j=j+1;
            row((i-1)*blk+j)=i;
            col((i-1)*blk+j)=i2;
        else % i2>i
            j=j+1;
            row((i-1)*blk+j)=i2;
            col((i-1)*blk+j)=i;
        end

        if angles==1
            for p=1:k
                i3=Ind(i, p);
                if i3>i2
                    j=j+1;
                    row((i-1)*blk+j)=i3;
                    col((i-1)*blk+j)=i2;
                end
            end
        end
    end
end

G=sparse(row, col, 1, n, n);

end

