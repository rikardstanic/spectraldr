import numpy as np
from numpy.linalg import svd, norm
from scipy.sparse.linalg import svds
from .utils import centering

class Pca:
    """
        Principal Component Analysis (PCA).

        Parameters:

            n_components - Embedding dimension p.

            replace - Boolean value that indicates whether input
                data matrix X (of shape (n, d) with n samples and d
                features) should be replaced with centered
                matrix Xc in case X is not already centered.

            solver - If solver="direct" then svd() is called for
                computation of singular value decomposition of
                centered data matrix Xc. Otherwise specify
                iterative solver to be used upon call to svds().
                Supported values "arpack", "propack", "lobpcg".

            ncv, tol, maxiter - Configuration options for iterative
                solver when solver!="direct". See scipy.sparse.linalg.svds()
                for details.

        Attributes:

            n_samples - Number of samples n in input data.

            n_features - Number of features d in input data.

            singular_values - Ndarray containing singular values of
                centered data matrix Xc. Descending order.

            directions - Ndarray of shape (d, p) whose columns are
                direction vectors of leading p principal axes in descending
                order of singular values.

            embedding - PCA embedding of dimension p. Ndarray of shape
                (n, p).

            explained_variance_ratios - Ndarray containing explained
                variance ratio on each of the leading p principal
                axis when solver!="direct" or all d principal
                axis when solver="direct".

            total_explained_variance_ratio - Total explained variance
                ratio on p leading principal axis used in
                construction of embedding.
            
    """
    def __init__(self, n_components=2, replace=False, solver="direct", \
                 ncv=None, tol=0, maxiter=None):
        self.n_components=n_components
        self.replace=replace
        self.solver=solver
        self.ncv=ncv
        self.tol=tol
        self.maxiter=maxiter

    def fit_transform(self, X):
        n, d=X.shape
        self.n_samples=n
        self.n_features=d
        p=self.n_components

        if p>min(n, d): # Dimension choice for PCA should be at most min(n, d).
            raise Exception("Dimension greater than min(n, d)!")
        elif self.solver!="direct" and self.solver!="propack" and p==min(n, d):
            raise Exception(f"Dimension greater than min(n, d)-1 for solver {self.solver}!")

        X=centering(X, left=True, replace=self.replace)# Check and perform centering.

        # SVD on centered data.
        if self.solver=="direct":
            _, s, Vh=svd(X, full_matrices=False)
        elif self.solver=="arpack" or self.solver=="propack" \
             or self.solver=="lobpcg":
            _, s, Vh=svds(X, k=p, ncv=self.ncv, tol=self.tol, \
                          which="LM", maxiter=self.maxiter, \
                          return_singular_vectors="vh", solver=self.solver)
            ind=np.argsort(s)[::-1]
            s=s[ind]# svds() does not return sorted singular values
            Vh=Vh[ind, :]
        else:
            raise Exception(f"Unsupported solver '{self.solver}'!")

        self.singular_values=s

        # Directions of principal axes are top p right singular vectors
        # of matrix Xc when observations are stacked row wise.
        U=Vh[:p, :].T
        self.directions=U

        Y=X@U

        self.embedding=Y

        if self.solver!="direct":
            ns=norm(X)**2# We dont have all singular values so have to
            # compute squared norm.
        else:
            ns=np.sum(s**2)

        self.explained_variance_ratios=s**2/ns
        self.total_explained_variance_ratio=np.sum(self.explained_variance_ratios[:p])

        return Y
