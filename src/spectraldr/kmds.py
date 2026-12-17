import warnings
import numpy as np
from numpy.linalg import eigh, norm
from scipy.sparse.linalg import eigsh
from .utils import double_centering

class Kmds:
    """
        Kernel MDS

        Represents generalization of Kernel MDS where symmetric double
        centered similarity HKH is reconstructed with dot product in embedding;
        K is symmetric matrix specified on fit_transform() call.
        Matrix HKH does not need no be positive semidefinite (PSD) but it
        must have at least one positive eigenvalue.

        H - Is centering matrix of order n where n is number of samples.

        Parameters:

            n_components - Embedding dimension p. Must be <= r where r
                is number of positive eigenvalues of HKH. If p>r then
                embedding is r dimensional.

            replace - Boolean value that designates whether input matrix K
                should be replaced with double centered matrix HKH in case
                K is not already double centered. Kernel matrix is of order n
                where n is number of samples so it can be large.

            solver - If solver="direct" then eigh() is called. When
                solver="arpack" then scipy.sparse.linalg.eigsh() is called
                to compute just needed eigenpairs.

            ncv, tol, maxiter - Configuration parameters when solver="arpack".
                See eigsh() documentation for details.

        Attributes:

            n_samples - Order n of similarity matrix HKH.

            eigenvalues - Eigenvalues of matrix HKH in descending order.
                These are all eigenvalues when solver="direct" and just
                p lead eigenvalues otherwise.

            norm - Norm of matrix HKH. When only p eigenvalues are
                computed (solver="arpack") error can be computed using
                norm:
                    error=np.sqrt((norm**2-np.sum(eigenvalues**2)))

            embedding - Embedding Y of dimension min(p, r) where p is
                n_components and r number of positive eigenvalues of
                matrix HKH. This is matrix of shape (n, min(p, r)).

            error - Reconstruction error of similarity HKH with
                inner product in embedding i.e. |HKH-YY.T|_F.

            error_rel - Relative reconstruction error |HKH-YY.T|_F/|HKH|_F.
    """
    def __init__(self, n_components=2, replace=False, solver="direct", ncv=None, \
                 tol=0, maxiter=None):
        self.n_components=n_components
        self.replace=replace
        self.solver=solver
        self.ncv=ncv
        self.tol=tol
        self.maxiter=maxiter

    def fit_transform(self, K):
        assert len(K.shape)==2 and K.shape[0]==K.shape[1]
        assert np.allclose(K, K.T)

        n=K.shape[0]
        p=self.n_components

        self.n_samples=n

        # Symmetric double centered matrix K=HKH always has at least one
        # zero eigenvalue associated with constant eigenvector.
        # So dimension must always be less than n.
        if p>n-1:
            raise Exception("Dimension must be less than number of samples!")

        # Skip centering along with check when K is already double centered.
        if not hasattr(self, "_skip") or not self._skip:
            K=double_centering(K, replace=self.replace)

        if self.solver=="direct":
            v, V=eigh(K)
        elif self.solver=="arpack":
            v, V=eigsh(K, k=p, which="LA", ncv=self.ncv, maxiter=self.maxiter, \
                       tol=self.tol)
        else:
            raise Exception(f"Unknown solver {self.solver}")

        # Positive eigenvalue count. Positive eigenvalue counting includes
        # zero eigenvalues that appear positive. Such dimensions can
        # always be discarded after eigenvalues are inspected.
        q=len((v>0).nonzero()[0])

        if q==0:
            raise Exception("Kernel matrix has zero positive eigenvalues!")
        
        if q<p:
            warnings.warn(f"Kernel matrix has {q} positive eigenvalues. "+\
                          "Constructing {q}-dimensional embedding.")
            p=q
        
        ind=np.argsort(v)[::-1]
        v=v[ind]
        
        self.eigenvalues=v

        if self.solver=="direct":
            nrm=np.sqrt(np.sum(v**2))
        else:
            nrm=norm(K)
            
        self.norm=nrm
        
        V=V[:, ind[:p]]
        Y=V

        for i in range(p):
            Y[:, i]*=np.sqrt(v[i])

        self.embedding=Y

        self.error=np.sqrt(np.abs(nrm**2-np.sum(v[:p]**2)))
        self.error_rel=self.error/nrm

        return Y
