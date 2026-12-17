function [Y, details] = mvu(X, k, varargin)
%mvu: Maximum Variance Unfolding (MVU)
%   (Semidefinite Embedding, SDE)
%
% References:
% [1] K.Q.Weinberger, L.K.Saul. An Introduction to Nonlinear
% Dimensionality Reduction by Maximum Variance Unfolding.
% [2] K.Q.Weinberger, L.K.Saul. Unsupervised Learning of Image 
%   Manifolds by Semidefinite Programming.
%

n=size(X, 1);

pars=struct;
pars.angles=1;
pars.slack=1;
pars.factor=1e-04;
pars.sedumi.eps=1e-07;
pars.sedumi.bigeps=1e-03;
pars.sedumi.maxiter=150;

for i=1:2:length(varargin)-1
    key=varargin{i};
    val=varargin{i+1};
    switch key
        case "angles"
            pars.angles=val;
        case "slack"
            pars.slack=val;
        case "factor"
            pars.factor=val;
		case "maxiter"
			pars.sedumi.maxiter=val;
        case "filepath"
            pars.filepath=val;
        otherwise
            error("Unsupported key '%s'!", key)
    end
end

if isfield(pars, "filepath")
    if pars.filepath~=""
        fid=fopen(pars.filepath, "w");
    else
        fid=0;
    end
else
    fid=1;
end

pars.sedumi.fid=fid;

myfprintf(fid, "%s MVU %s\n\n", repmat('=', 1, 36), repmat('=', 1, 36));

myfprintf(fid, "Data shape:\n    samples: %d\n    features: %d\n\n", n, size(X, 2));
myfprintf(fid, "Parameters:\n" + ...
    "    k: %d\n"+ ...
    "    angles: %d\n" + ...
    "    slack: %d\n" + ...
    "    factor: %d\n" + ...
    "    maxiter: %d\n\n",...
    k, pars.angles, pars.slack, ...
    pars.factor, pars.sedumi.maxiter);

Ind=knn(X, k);

A=getgraph(Ind, k, pars.angles);

[row, col]=find(A);

myfprintf(fid, "Total number of edges in MVU graph: %d\n\n", length(row));

if length(bfsearch(graph(A, "lower"), 1))<n
    error("k-neighbors graph is not connected!")
end


nz=length(row);

rowA=zeros(4*nz+n^2, 1);
colA=zeros(4*nz+n^2, 1);
valA=zeros(4*nz+n^2, 1);

b=zeros(nz+1, 1);

for i=1:nz
    i1=row(i);
    i2=col(i);
    rowA((i-1)*4+1:i*4)=i;
    colA((i-1)*4+1:i*4)=[(i2-1)*n+i2, (i1-1)*n+i1, (i2-1)*n+i1, (i1-1)*n+i2];
    valA((i-1)*4+1:i*4)=[1, 1, -1, -1];
    b(i)=norm(X(i1, :)-X(i2, :))^2;
end

rowA(4*nz+1:end)=nz+1;
colA(4*nz+1:end)=1:n^2;
valA(4*nz+1:end)=1;

A=sparse(rowA, colA, valA, nz+1, n^2);


ind=zeros(n, 1);
for i=1:n
    ind(i)=(i-1)*(n+1)+1;
end

c=sparse(ind, 1, -1, n^2, 1);

bmin=min(b(1:end-1));
bmax=max(b);
s=1;
if bmin>1e-06
    s=bmin/1e-06;
    b=b/s;
elseif bmin<1e-06 && bmin>0
    t=bmax/(bmin/1e-06);
    if t<1e+02
        s=bmin/1e-06;
        b=b/s;
    end
end

if pars.slack==0
    KK.s=n;
elseif pars.slack==1
    KK.s=[n, n];
    c=[pars.factor*c; -c];
    A=[A -A];
elseif pars.slack==2
    KK.l=nz;
    KK.s=n;
    c=[(1-pars.factor)*sparse(ones(nz, 1)); pars.factor*c];
    A=[speye(nz+1, nz) A];
else
    error("Unsupported value %d of the 'slack' parameter!", pars.slack)
end

warning("off")
[x, y, info]=sedumi(A, b, c, KK, pars.sedumi);
warning("on")

if pars.slack==0
    K=mat(x, n);
elseif pars.slack==1
    details.normsl=norm(x(n^2+1:end));
	K=mat(x(1:n^2), n);
    details.norm=norm(K, "fro");
else
    K=mat(x(KK.l+1:end), n);
    details.slack=x(1:KK.l);
    details.normsl=norm(details.slack);
end

if s~=1
    K=K*s;
end

[V, D]=eig(K);
eigvals=real(diag(D));
[eigvals, ind]=sort(eigvals, "descend");
V=V(:, ind);
eigvals(eigvals<0)=0;
for i=1:n
    V(:, i)=V(:, i)*sqrt(eigvals(i));%kMDS
end
Y=V;

details.bmin=bmin;
details.bmax=bmax;
details.s=s;
details.numerr=info.numerr;
details.pinf=info.pinf;
details.dinf=info.dinf;
details.feasratio=info.feasratio;
details.rgap=abs(c'*x-b'*y)/(1+abs(c'*x)+abs(b'*y));
details.pres=norm(A*x-b)/(1+norm(b));
s=c-A'*y;
details.dres=norm(A'*y+s-c)/(1+norm(c));

details.K=K;
details.iter=info.iter;
details.nconstr=nz+1;
details.eigvals=eigvals;
details.row=row;
details.col=col;

myfprintf(fid, "%s\n", repmat('=', 1, 77));
if fid>2
    fclose(fid);
end
end

