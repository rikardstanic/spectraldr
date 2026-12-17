import numpy as np
from numpy.linalg import norm
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import connected_components
from scipy.sparse import eye
from scipy.sparse.linalg import eigsh
from .utils import barycentric_coordinates

class Lle:
    """
        Locally Linear Embedding (LLE)

        Parameters:

            n_neighbors - Number of neighbors used for construction of kNN
                graph.

            n_components - Dimensionality of embedding.

            reg - Regularization parameter used for strengthening diagonal
                of local Gram matrices that are not positive definite.

            sigma, ncv, tol, maxiter - See scipy.sparse.linalg.eigsh().
                In LLE shift invert is used (sigma=0.0) to compute
                bottom eigenpairs needed for construction of LLE
                embedding. Apart from needing just few eigenpairs
                eigenproblem in LLE is sparse.

        Attributes:

            n_samples - Number of samples n in input data.

            n_features - Number of features in input data.

            nearest_neighbors - NearestNeighbors instance used to compute
                kNN graph.

            weight_matrix - Sparse (CSR) matrix W of order n that contains
                weights of linear reconstruction of points from their k
                nearest neighbors. i-th row contains k nonzero entries
                that represent weights of linear reconstruction of point xi
                from its k nearest neighbors.

            error_x - Error |X-WX|_F that represents error of reconstruction
                of points xi as linear combination of neighbors.

            error_rel_x - |X-WX|_F/|X|_F. Relative error value.

            eigenvalues - Bottom p nonzero eigenvalues of matrix M=(I-W).T(I-W)
                associated with features in LLE embedding.

            embedding - LLE embedding.

            error - Reconstruction error |Y-WY|_F in embedding.

            error_rel  - |Y-WY|_F/|Y|_F. Relative error value.
    """
    def __init__(self, n_neighbors=5, n_components=2, reg=0.1, sigma=0.0, \
                 ncv=None, tol=0, maxiter=None):
        self.n_neighbors=n_neighbors
        self.n_components=n_components
        self.reg=reg
        self.sigma=sigma
        self.ncv=ncv
        self.tol=tol
        self.maxiter=maxiter

    def fit_transform(self, X):
        """
            Parameters:

                X - float ndarray of shape (n, d) with n samples/rows and
                    d features/columns.

            Returns:

                Y - Ndarray of shape (n, p). LLE embedding.
        """
        n, d=X.shape
        self.n_samples=n
        self.n_features=d

        p=self.n_components

        # In LLE connectivity of kNN graph ensures that matrix M has
        # exactly one zero eigenvalue associated with constant vector.
        # Embedding is constructed from bottom p eigenvectors associated with
        # positive eigenvalues. Thus we compute p+1 bottom eigenvectors and
        # discard constant/smallest eigenvector. Also eigsh() can not
        # compute all eigenvectors of order n matrix but at most n-1.
        # Because we take p+1 eigenvectors it must be p+1<n.
        if p>=n-1:
            raise Exception("Dimension must be less than n-1!")

        nn=NearestNeighbors(n_neighbors=self.n_neighbors).fit(X)
        Ind=nn.kneighbors(return_distance=False)
        
        W, cost=barycentric_coordinates(X, Ind, self.reg)

        if connected_components(W, directed=True, return_labels=False)!=1:
            raise Exception("Disconnected graph!")

        self.nearest_neighbors=nn
        self.weight_matrix=W

        self.error_x=np.sqrt(cost)
        self.error_rel_x=self.error_x/norm(X)

        M=eye(n, format="csr")-W
        M=M.T@M # M=(I-W).T(I-W) is usually sparse matrix.

        v, V=eigsh(M, k=p+1, sigma=self.sigma, which="LM", ncv=self.ncv, \
                   tol=self.tol, maxiter=self.maxiter)# SHIFT INVERT

        ind=np.argsort(v)
        ind=ind[1:]# Skip bottom eigenpair.

        v=v[ind]
        V=V[:, ind]

        self.eigenvalues=v
        Y=np.sqrt(n)*V
        self.embedding=Y

        self.error=np.sqrt(n*np.sum(np.abs(v)))
        self.error_rel=self.error/np.sqrt(n*self.n_components)

        return Y
