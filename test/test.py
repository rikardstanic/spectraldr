from sklearn.datasets import make_swiss_roll

X, t=make_swiss_roll(n_samples=1000, random_state=0)

##from spectraldr.pca import Pca
##pca=Pca(n_components=2)
##Y=pca.fit_transform(X)

##from spectraldr.kmds import Kmds
##G=X@X.T
##kmds = Kmds(n_components=2)
##Y=kmds.fit_transform(G)

##from spectraldr.cmds import Cmds
##from sklearn.metrics.pairwise import pairwise_distances
##D=pairwise_distances(X)
##cmds=Cmds(n_components=2, solver="arpack")
##Y=cmds.fit_transform(D)
##print(cmds.kmds.eigenvalues)

from spectraldr.isomap import Isomap
iso=Isomap(n_neighbors=15, solver="arpack")
Y=iso.fit_transform(X, p=2)
print(iso.kmds.error_rel)

##from spectraldr.lle import Lle
##lle=Lle(n_neighbors=12, n_components=2)
##Y=lle.fit_transform(X)
##print(lle.error_rel_x, lle.error_rel)

##from spectraldr.leig import Leig
##leig=Leig(n_neighbors=15, affinity="standard", normalized_cut=False)
##Y=leig.fit_transform(X)

##from spectraldr.mvu import Mvu
##mvu=Mvu(n_neighbors=6, angles=False)
##Y=mvu.fit_transform(X, 2)

import matplotlib.pyplot as plt

fig, ax=plt.subplots()
ax.scatter(Y[:, 0], Y[:, 1], c=t, s=12.5, cmap=plt.cm.jet)
ax.set_aspect("equal")
plt.show()
