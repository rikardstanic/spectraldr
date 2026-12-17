from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import numpy as np
from scipy.sparse import csc_matrix
import spectraldr.mvulib as mvulib
import matlab


def matlab_double(value):
    return matlab.double(np.array([value]).astype(np.float64), size=(1, 1))

def read_log(log_path, event, read_timeout=0.5):
    log_position=0
    partial_line=""
    while not event.is_set():
        if log_path.exists():
            with open(log_path, "r", encoding="utf-8") as f:
                f.seek(log_position)
                new_text=f.read()
                log_position=f.tell()

            text=partial_line+new_text

            lines=text.split("\n")
            partial_line=lines.pop()

            for line in lines:
                print(line.rstrip("\r"))

        event.wait(timeout=read_timeout)
        
    with open(log_path, "r", encoding="utf-8") as f:
        f.seek(log_position)
        remaining=f.read()

    text=partial_line+remaining

    if text:
        for line in text.splitlines():
            print(line)
            

class Mvu:
    """
        Maximum Variance Unfolding (MVU).

        References:
            [1] K.Q.Weinberger, L.K.Saul. An Introduction to Nonlinear
                Dimensionality Reduction by Maximum Variance Unfolding.
            [2] K.Q.Weinberger, L.K.Saul. Unsupervised Learning of
                Image Manifolds by Semidefinite Programming.

        Parameters:

            n_neighbors - Number of neighbors used in construction of
                kNN graph. MVU graph is derived from this kNN graph
                based on value of the angles parameter.

            angles - Boolean parameter that indicates whether angles
                to k nearest neighbors should be reconstructed alongside
                distances. When angles is set to True MVU graph
                has greater number of edges thus increasing number of
                local isometry constraints in semidefinite problem.

            slack - Values 0, 1 or 2 (Default 1). Value 0 indicates
                MVU semidefinite problem is solved directly without
                introduction of slack variables. Value 1 designates a
                model where second positive semidefinite variable of
                order n is introduced in the MVU optimization.
                This doubles the semidefinite variable size but is
                hardly significant since MVU is limited to datasets
                with n~2000 samples due to its computational
                complexity.

            factor - Value that defines slack penalty in modified
                semidefinite problem when slack variables are used.
                Does not require modifcation (as a rule).

            maxiter - Maximum number of semidefinite programming
                iterations (Default in SeDuMi 150).

            verbose - Whether to include output during execution.
                Includes SeDuMi's output from MATLAB.

        Attributes:

            n_samples - Number of samples n in last observed dataset.

            n_features - Number of features d in last dataset.

            kernel - Matrix K of order n that represents solution to
                the MVU optimization.

            adjacency_matrix - Sparse lower triangular (CSC)
                adjacency matrix of the (undirected) MVU graph.

            eigenvalues - Numpy array of eigenvalues of the kernel
                matrix K. Descending order.

            solver_info - Dictionary that represents solver
                related information. Most important keys are:

                pinf, dinf - Primal/Dual infeasible 0 or 1. This
                    tells us if solver has found certificate showing
                    that primal/dual problem is infeasible.
                    On sucessful solve it must be pinf=0=dinf.

                rgap, pres, dres - Relative Gap, Relative Primal
                    Residual and
                    Relative Dual Residual. These values must not exceed
                    solver precision given by SeDuMi parameter
                    eps=1e-07
                    by many orders of magnitude (3 or more). Ideally
                    all three should be smaller than eps=1e-07.

                norm - Norm of first PSD variable that corresponds to
                    MVU optimization when slack=1.

                norm_slack - Norm of second PSD variable that corresponds
                    to slack matrix when slack=1. Slack matrix norm should
                    ideally be at least 6 orders of magnitude smaller than
                    norm.

                SUCESSFUL SOLVE EXAMPLE:

                    eps=1e-07 (we set internally in MATLAB and do not allow
                    user to modify this).

                    pinf=0=dinf
                    rgap=1e-06, pres=3e-07, dres=1e-10
                    norm=252.5, norm_slack=1e-04

            n_components - Embedding dimension p. This is set on call to
                transform() and fit_transform().

            embedding - MVU embedding Y. Ndarray of shape (n, p).

            error - kMDS reconstruction error of MVU kernel matrix:
                |K-YY.T|_F. Error of reconstruction of the kernel matrix
                K with scalar product in embedding.

            error_rel - Relative value of kMDS reconstruction error:
                |K-YY.T|_F/|K|_F.
            
    """
    def __init__(self, n_neighbors=5, angles=True, slack=1, factor=1e-04, \
                 maxiter=150, verbose=True, read_timeout=0.5):
        self.n_neighbors=n_neighbors
        self.angles=angles
        self.slack=slack
        self.factor=factor
        self.maxiter=maxiter
        self.verbose=verbose
        self.read_timeout=read_timeout

        self.n_samples=None
        self.n_features=None
        self._Y=None
        self.kernel=None
        self.adjacency_matrix=None
        self.eigenvalues=None
        self.slack_vec=None
        self.solver_info=None
        self.n_components=None
        self.embedding=None
        self.error=None
        self.error_rel=None

    def fit(self, X):
        n=X.shape[0]
        self.n_samples=n
        self.n_features=X.shape[1]

        # Zahtjev MATLAB Runtime-a.
        X=np.ascontiguousarray(X.astype(np.float64))
        X=matlab.double(X, size=X.shape)

        k=matlab_double(self.n_neighbors)

        pars=["angles", matlab_double(self.angles), \
             "slack", matlab_double(self.slack), \
             "factor", matlab_double(self.factor), \
             "maxiter", matlab_double(self.maxiter), \
             "filepath", "" \
             ]
        
        if not self.verbose:
            lib=mvulib.initialize()
            Y, details=lib.mvu(X, k, *pars, nargout=2)
            lib.terminate()
        else:
            with TemporaryDirectory(prefix="matlab_") as tmpdir:
                log_path=(Path(tmpdir)/"matlab.log").resolve()
                pars[-1]=str(log_path)

                done=Event()
                result=[None]*2

                def worker():
                    try:
                        lib=mvulib.initialize()
                        # Otpušta Pythonov GIL. Druge Python niti mogu raditi.
                        Y, details=lib.mvu(X, k, *pars, nargout=2)
                        lib.terminate()
                        result[0]=Y
                        result[1]=details
                    finally:
                        done.set()

                thread=Thread(target=worker)
                thread.start()

                read_log(log_path, done, read_timeout=self.read_timeout)

            Y, details=result
                
        Y=np.array(Y)
        self._Y=Y
        self.kernel=np.array(details["K"])
        
        # MATLAB indeksi počinju od 1.
        row=np.array(details["row"]).flatten()-1
        col=np.array(details["col"]).flatten()-1
        # Donje trokutasta matrica -> CSC
        self.adjacency_matrix=csc_matrix((np.repeat(1, len(row)), (row, col)), \
                                         shape=(n, n), dtype="int")
        
        self.eigenvalues=np.array(details["eigvals"]).flatten()

        self.solver_info={
            "n_constraints": int(details["nconstr"]), \
            "iter": int(details["iter"]), \
            "numerr": int(details["numerr"]), \
            "pinf": int(details["pinf"]), \
            "dinf": int(details["dinf"]), \
            "feasratio": details["feasratio"], \
            "rgap": details["rgap"], "pres": details["pres"], \
            "dres": details["dres"], \
            "bmin": details["bmin"], "bmax": details["bmax"], \
            "s": details["s"], \
            "norm": None, "norm_slack": None
            }
            
        self.slack_vec=None
        if self.slack:
            self.solver_info["norm_slack"]=details["normsl"]
            if self.slack==1:
                self.solver_info["norm"]=details["norm"]
            elif self.slack==2:
                self.slack_vec=np.array(details["slack"]).flatten()

        self.n_components=None
        self.embedding=None
        self.error=None
        self.error_rel=None

        return self

    def transform(self, p):
        if self._Y is None:
            raise Exception("Call Mvu.fit() before calling Mvu.transform()!")
        Y=self._Y[:, 0:p]
        self.embedding=Y
        self.n_components=p
        kmds_cost=np.sum(self.eigenvalues[p:]**2)
        self.error=np.sqrt(kmds_cost)
        self.error_rel=self.error/np.sqrt(np.sum(self.eigenvalues**2))

        return Y

    def fit_transform(self, X, p):
        return self.fit(X).transform(p)

