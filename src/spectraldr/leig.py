import numpy as np
from numpy.linalg import norm
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import rbf_kernel
from scipy.sparse import csr_matrix, eye, diags
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components

class Leig:
    """
        Laplacian Eigenmaps (LEIG) / Spectral Clustering (SC)

        Laplacian Eigenmaps coincedes with Spectral Clustering.

        Parameters:

            n_neighbors - Number of neighbors used for construction of kNN
                graph when sparse affinity is used (affinity="standard" or
                "rbf_sparse").

            n_components - Dimensionality of embedding.
            
            affinity - When "standard", undirected kNN graph with all weights
                to neighbors set to 1 is used. When "rbf_sparse", undirected
                kNN graph is used but weights to nearest neighbors are obtained
                by evaluating RBF function on pairs of neighbouring points.
                When affinity="rbf" then rbf weights are assigned for all
                pairs of points (complete graph is used).

            gamma - Value of gamma parameter in RBF kernel :
                RBF(x_i, x_j)=exp(-gamma*|x_i-x_j|_2^2). gamma should be
                nonnegative.

            normalized_cut - Defines which conditions are used in LEIG/SC
                optimization. If True then conditions Y^TDY=I_p and Y^TD1=0
                are used. This corresponds to spectral clustering
                motivated by normalized cut.
                If False then conditions are Y^TY=I_p and Y^T1=0.
                This corresponds to use of average cut in spectral clustering.

            solver - "direct" or "arpack". When sparse affinity is used
                solver must be iterative arpack solver. When
                affinity="rbf" (dense rbf) then direct or iterative solver
                can be used. For sparse affinity LEIG reduces to
                sparse eigenvalue problem.

            sigma, ncv, tol, maxiter - Parameters for iterative solver.
                See scipy.sparse.linalg.eigsh(). As in LLE, shift invert
                (sigma=0.0) is used for obtaining bottom eigenpairs of
                normalized Laplacian matrix when normalized_cut=True
                or Laplacian matrix when normalized_cut=False.

        Attributes:

            n_samples - Number of samples n in input data.

            n_features - Number of features d in input data.

            nearest_neighbors - NearestNeighbors instance used for
                computing kNN graph when affinity is sparse.

            affinity_matrix - Symmetric sparse matrix that represents undirected
                connected weighted graph in LEIG/SC. Saved only
                when affinity is sparse.

            degrees - Array of degrees for each of the n vertices.

            eigenvalues - Bottom p positive eigenvalues of normalized
                Laplacian matrix when normalized_cut=True or
                Laplacian matrix otherwise. Ascending order.

            embedding - LEIG/SC embedding Y.

            cost -  LEIG cost function value for embedding Y.
    """
    def __init__(self, n_neighbors=5, n_components=2, affinity="standard", \
                 gamma=None, normalized_cut=True, \
                 solver="arpack", sigma=0.0, ncv=None, tol=0.0, maxiter=None):
        self.n_neighbors=n_neighbors
        self.n_components=n_components
        self.affinity=affinity
        self.gamma=gamma
        self.normalized_cut=normalized_cut
        self.solver=solver
        self.sigma=sigma
        self.ncv=ncv
        self.tol=tol
        self.maxiter=maxiter

    def fit_transform(self, X):
        n, d=X.shape
        self.n_samples=n
        self.n_features=d

        k=self.n_neighbors
        p=self.n_components
        affinity=self.affinity

        # Iteratve solver cant compute all eigenpairs of order n matrix.
        # We take bottom p+1 eigenpairs and discard smallest eigenpair with
        # eigenvalue zero. Thus it must be p+1<n.
        if self.solver=="arpack" and p>=n-1:
            raise Exception("Dimension must be less than n-1 for iterative solver!")
        elif self.solver=="direct" and p>=n:
            # Since bottom eigenvector is omitted dimension in LEIG can be
            # at most n-1 when all eigenpairs can be computed (direct solver).
            raise Exception("Dimension must be less than n!")

        if affinity.startswith("rbf"):# "rbf" or "rbf_sparse"
            if self.gamma is None:
                gamma=1.0/d
            elif self.gamma>=0:
                gamma=self.gamma
            else:
                raise Exception("Gamma parameter must be nonnegative!")

        self.nearest_neighbors=None
        self.affinity_matrix=None
        
        if affinity=="standard" or affinity=="rbf_sparse":
            nn=NearestNeighbors(n_neighbors=k).fit(X)
            self.nearest_neighbors=nn

            Ind=nn.kneighbors(return_distance=False)

            row=np.zeros(n*k)# Sparse weight matrix construction.
            col=np.zeros(n*k)
            val=np.zeros(n*k)

            for i in range(n):
                ind=Ind[i, :]
                row[i*k:(i+1)*k]=i
                col[i*k:(i+1)*k]=ind
                if affinity=="standard":
                    val[i*k:(i+1)*k]=1
                else:
                    xi=X[i, :]
                    for j in range(k):
                        val[i*k+j]=np.exp(-gamma*norm(xi-X[ind[j], :])**2)
                        
            W=csr_matrix((val, (row, col)), shape=(n, n))
            W=W.maximum(W.T) # Making matrix W symmetric.

            self.affinity_matrix=W

            # Connectivity is assumption in LEIG/SC.
            if connected_components(W, directed=False, return_labels=False)!=1:
                raise Exception("Disconnected graph!")
        elif affinity=="rbf":
            if k is not None:
                raise Exception("Affinity 'rbf' does not allow neighborhood definition!")

            W=rbf_kernel(X, gamma=gamma)

            for i in range(n):# Simple graph. No self adjacency.
                W[i, i]=0
        else:
            raise Exception(f"Unknown affinity '{affinity}'!")

        d=np.array(W.sum(axis=1)).flatten()
        self.degrees=d

        if not np.all(d>0):
            raise Exception("Degrees of all vertices must be positive!")

        if self.normalized_cut:
            # Normalized Laplacian matrix construction.
            # L^{norm}=D^{-1/2}LD^{-1/2}=I-D^{-1/2}WD^{-1/2}
            # Where D^{-1/2} is inverse of sqrt(D), obtained by
            # inverting diagonal elements in sqrt(D). 
            if affinity!="rbf":
                #sparse
                Dinv=diags(1/np.sqrt(d))
                L=eye(n, format="csr")-Dinv@W@Dinv
            else:
                # dense. writing over matrix W.
                L=W
                for i in range(n):
                    L[i, :]*=1/np.sqrt(d[i])# D^{-1/2}W
                for i in range(n):
                    L[:, i]*=-1/np.sqrt(d[i])# -D^{-1/2}WD^{-1/2}
                for i in range(n):# I-D^{-1/2}WD^{-1/2}=L^{norm}
                    L[i, i]+=1
        else:
            # We need just Laplacian matrix L=D-W.
            if affinity!="rbf":# sparse
                L=diags(d)-W
            else:
                #dense
                L=W
                L*=-1
                for i in range(n):
                    L[i, i]+=d[i]

        if self.solver=="arpack":
            v, V=eigsh(L, k=p+1, sigma=self.sigma, which="LM", \
                       ncv=self.ncv, tol=self.tol, maxiter=self.maxiter)
        elif self.solver=="direct":
            v, V=eigh(L)
        else:
            raise Exception(f"Unknown solver {self.solver}")

        ind=np.argsort(v)
        ind=ind[1:p+1]# Skip smallest eigenpair corresponding to eigenvalue zero.

        v=v[ind]
        self.eigenvalues=v

        V=V[:, ind]
        Y=V

        if self.normalized_cut:
            for i in range(n):# Eigenvectors of L^{norm} need to be multiplied
                # by D^{-1/2} to produce generalized eigenvectors of
                # symmetric definite pair (L, D).
                Y[i, :]*=1/np.sqrt(d[i])

        self.embedding=Y

        self.cost=2*np.sum(v)

        return Y
