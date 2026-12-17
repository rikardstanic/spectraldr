import numpy as np
import numpy.linalg as la
from scipy.sparse import csr_matrix

def centering(X, left=True, replace=False):
    m, n=X.shape

    Xc=X

    if left:
        mean=np.zeros(n)
        for i in range(m):
            mean+=X[i, :]
        mean*=1/m

        if not np.allclose(mean, 0.0):
            if not replace:
                Xc=X.copy()
            for i in range(m):
                Xc[i, :]-=mean
    else:
        mean=np.zeros(m)
        for i in range(n):
            mean+=X[:, i]
        mean*=1/n

        if not np.allclose(mean, 0.0):
            if not replace:
                Xc=X.copy()
            for i in range(n):
                Xc[:, i]-=mean
    return Xc

def double_centering(X, replace=False):
    m, n=X.shape

    Xc=X

    mean_rows=np.zeros(n)
    mean_cols=np.zeros(m)

    for i in range(m):
        mean_rows+=X[i, :]
    mean_rows*=1/m

    for i in range(n):
        mean_cols+=X[:, i]
    mean_cols*=1/n

    mean_all=1/n*np.sum(mean_rows)

    if not np.allclose(mean_rows, 0.0) or not np.allclose(mean_cols, 0.0) \
       or not np.allclose(mean_all, 0.0):
        if not replace:
            Xc=X.copy()
        for i in range(m):
            Xc[i, :]-=mean_rows+(mean_cols[i]-mean_all)
    return Xc

def barycentric_coordinates(X, Ind, reg=0.1):
    n, k=Ind.shape

    row=np.empty(n*k)
    col=np.empty(n*k)
    val=np.empty(n*k)

    cost=0.0
    
    for i in range(n):
        ind=Ind[i, :]
        Gi=X[i, :]-X[ind, :]
        Gi=Gi@Gi.T

        pd=True
        
        if la.matrix_rank(Gi)<k:
            eps=np.trace(Gi)*reg**2/k
            for j in range(k):
                Gi[j, j]+=eps
            pd=False

        Ginv=la.inv(Gi)
        w=Ginv.sum(axis=1)
        s=np.sum(w)
        w/=s

        row[i*k:(i+1)*k]=i
        col[i*k:(i+1)*k]=ind
        val[i*k:(i+1)*k]=w

        cost+=1/s

        if not pd:
            cost-=eps*w.dot(w)

    W=csr_matrix((val, (row, col)), shape=(n, n))

    return W, cost
