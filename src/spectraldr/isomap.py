from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import connected_components, dijkstra
from .utils import double_centering
from .kmds import Kmds

class Isomap:
    """
        Isometric Mapping

        Represents reconstruction of dissimilarities, given by
        graph distance of input data points, with euclidean distance
        in embedding. Isomap thus reduces to reconstruction of
        similarity:

            K=-0.5HD_G^2H

        where D_G=[d_G(x_i, x_j)] is matrix of graph distance between
        all pairs of points. Isomap is special case of generalization
        of Classical MDS (Cmds class) and special case of
        generalization of Kernel MDS (Kmds class).

        Parameters:

            n_neighbors - Number of neighbors used to construct
                undirected kNN graph used by Isomap to measure
                graph distances between all pairs of points.

            radius - Positive float. Used when n_neighbors is set to
                None. In this case (undirected) radius neighbors
                graph is used instead of a kNN graph.

            solver, ncv, tol, maxiter - Parameters used by Kernel MDS.
                See Kmds class.

        Attributes:

            nearest_neighbors - NearestNeighbors instance used to compute
                Isomap graph.

            distance_matrix - matrix of graph distance between all pairs
                of points. Saved only when private _save property
                exists and evaluates to true. Otherwise computed
                graph distance matrix is replaced by Isomap kernel.

            kmds - Instance of Kmds class used to compute embedding.

            embedding - Shorthand for Isomap.kmds.embedding.
            
    """
    def __init__(self, n_neighbors=5, radius=None, solver="direct", \
                 ncv=None, tol=0, maxiter=None):
        self.n_neighbors=n_neighbors
        self.radius=radius
        self.solver=solver
        self.ncv=ncv
        self.tol=tol
        self.maxiter=maxiter

    def fit(self, X):
        self.n_samples, self.n_features=X.shape

        if self.n_neighbors:
            nn=NearestNeighbors(n_neighbors=self.n_neighbors).fit(X)
            A=nn.kneighbors_graph(mode="distance")
        elif self.radius:
            nn=NearestNeighbors(n_neighbors=None, radius=self.radius).fit(X)
            A=nn.radius_neighbors_graph(mode="distance")
        else:
            raise Exception("Neighborhood size undefined!")

        if connected_components(A, directed=False, return_labels=False)!=1:
            raise Exception("Isomap graph is not connected! Increase neighborhood size.")

        self.nearest_neighbors=nn

        D=dijkstra(A, directed=False)

        self.distance_matrix=None

        if hasattr(self, "_save") and self._save:
            K=D**2 # New matrix
            self.distance_matrix=D
        else:
            K=D
            K**=2 # Write over K

        K=double_centering(K, replace=True)
        K*=-0.5# K=-0.5HD_G^2H

        # Save Isomap kernel so that subsequent transform() calls
        # can be significantly less expensive.
        self._kernel=K

        self.kmds=None
        self.embedding=None

        return self

    def transform(self, p):
        if self._kernel is None:
            raise Exception("Isomap.fit() was never called!")
        
        kmds=Kmds(n_components=p, solver=self.solver, \
                      ncv=self.ncv, tol=self.tol, maxiter=self.maxiter)
        kmds._skip=True # Kernel is already double centered
        self.kmds=kmds
        Y=self.kmds.fit_transform(self._kernel)
        self.embedding=Y

        return Y

    def fit_transform(self, X, p):
        return self.fit(X).transform(p)
