import numpy as np
from .kmds import Kmds
from .utils import double_centering

class Cmds:
    """
        Generalization of Classical MDS to reconstruction of
        dissimilarities delta_{ij} with properties

        delta_{ij}>=0
        delta_{ii}=0
        delta_{ij}=delta_{ji}, i,j=1,...n

        with euclidean distance in embedding. This reduces to reconstruction
        of induced similarity:

        K=-0.5HD^2H

        where D=[delta_{ij}] is dissimilarity matrix and H is centering
        matrix of order n. Matrix K is symmetric
        and double
        centered so generalization of Kernel MDS is used (Kmds class).

        Parameters:

            n_components - Embedding/Configuration dimensionality.

            replace - Whether to replace input dissimilarity matrix D
                with matrix K of induced similarity.

            solver, ncv, tol, maxiter - Used by Kmds. See Kmds class.

        Attributes:

            n_samples - Number of samples. Order of dissimilarity matrix.
            
            kmds - Instance of Kmds class used to compute configuration.
    """
    def __init__(self, n_components=2, replace=False, solver="direct", \
                 ncv=None, tol=0, maxiter=None):
        self.n_components=n_components
        self.replace=replace
        self.solver=solver
        self.ncv=ncv
        self.tol=tol
        self.maxiter=maxiter

    def fit_transform(self, D):
        """
            Parameters:

                D - Dissimilarity (float) matrix (ndarray) of shape (n, n).

            Returns:

                Y - Embedding computed by Kmds.
        """
        assert len(D.shape)==2 and D.shape[0]==D.shape[1]
        assert np.allclose(D, D.T)
        assert np.all(D>=0)
        assert np.all(np.diag(D)==0)

        self.n_samples=D.shape[0]
        
        if not self.replace:
            K=D**2 # Creates new matrix
        else:
            K=D
            K**=2 # Computes squared dissimilarities in place.

        K=double_centering(K, replace=True)
        K*=-0.5# Induced similarity K=-0.5HD^2H
        
        kmds=Kmds(n_components=self.n_components,\
                  solver=self.solver, ncv=self.ncv, tol=self.tol, \
                  maxiter=self.maxiter)
        kmds._skip=True # K is already double centered
        self.kmds=kmds
        Y=self.kmds.fit_transform(K)

        return Y
