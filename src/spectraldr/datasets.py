import numpy as np
import numpy.linalg as la
from numpy.random import default_rng

def make_line(a, b, l, u, n_samples, noise=0.0, random_state=None):
    rng=np.random.default_rng(seed=random_state)
    xs=l + rng.random(n_samples)*(u-l)
    ys=a*xs+b
    X=np.column_stack((xs,ys))

    if noise:
        X+=rng.normal(scale=noise, size=(2,n_samples)).T
    return X, xs

def make_ellipsoid(n_samples=1000, a=1, b=1, c=1, noise=0.0, random_state=None):
    rng=default_rng(random_state)
    u=rng.random(size=n_samples)*2*np.pi
    v=rng.random(size=n_samples)*np.pi

    xs=a*np.cos(u)*np.sin(v)
    ys=b*np.sin(u)*np.sin(v)
    zs=c*np.cos(v)

    X=np.column_stack((xs, ys, zs))

    if noise:
        X+=rng.normal(loc=0.0, scale=noise, size=(3, n_samples)).T

    coord=[zs, ys, xs]
    semi_axes=[c, b, a]

    t=coord[np.argmax(semi_axes)]

    return X, t

def make_rectangle(n_samples=1000, width=5.0, height=1.0, hole=False, R=0.25, noise=0.0, random_state=None):
    rng=default_rng(random_state)
    xs=-width/2+rng.random(size=n_samples)*width
    ys=-height/2+rng.random(size=n_samples)*height
    zs=np.zeros(n_samples)

    X=np.column_stack((xs, ys, zs))

    if width>=height:
        t=xs
    else:
        t=ys

    if hole:
        mask=np.sqrt(xs**2+ys**2)>R
        X=X[mask, :]
        t=t[mask]
    if noise:
        X+=rng.normal(loc=0.0, scale=noise, size=(3, X.shape[0])).T

    return X, t

def make_twin_peaks(n_samples=1000, noise=0.0, random_state=None):
    """
        Twin Peaks:
        x=u
        y=v
        z=sin(pi*u)*tanh(3v)
        -1<=u,v<=1
    """
    rng=default_rng(random_state)

    u=-1+rng.random(size=n_samples)*2
    v=-1+rng.random(size=n_samples)*2
    xs=u
    ys=v
    zs=np.sin(np.pi*u)*np.tanh(3*v)
    X=np.column_stack((xs, ys, zs))
    t=zs

    if noise:
        X+=rng.normal(scale=noise, size=(3, n_samples)).T
    return X,t

def make_sphere(n_samples=1000, R=1.0, noise=0.0, mod=None, random_state=None):
    rng=default_rng(random_state)

    
    v=rng.random(size=n_samples)*np.pi

    if mod is None:
        u=rng.random(size=n_samples)*2*np.pi
    
        xs=R*np.cos(u)*np.sin(v)
        ys=R*np.sin(u)*np.sin(v)
        zs=R*np.cos(v)
        
    elif mod=="severed":
        u=rng.random(size=n_samples)*(2*np.pi-0.55)
        ind=(v < (np.pi - (np.pi / 8))) & (v > (np.pi / 8))
        xs=R*np.cos(u[ind])*np.sin(v[ind])
        ys=R*np.sin(u[ind])*np.sin(v[ind])
        zs=R*np.cos(v[ind])
    t=zs
        
    X=np.column_stack((xs, ys, zs))

    if noise:
        X+=rng.normal(scale=noise, size=(3, n_samples)).T

    return X, t

def make_torus(n_samples, r=2, R=3, noise=0.0, random_state=None):
    rng=default_rng(random_state)
    
    u=rng.random(size=n_samples)*(2*np.pi)
    v=rng.random(size=n_samples)*(2*np.pi)
    
    w=(R+r*np.cos(v))
    
    xs=w*np.cos(u)
    ys=w*np.sin(u)
    zs=r*np.sin(v)

    X=np.column_stack((xs, ys, zs))

    if noise:
        X+=rng.normal(loc=0.0, scale=noise, size=(n_samples, 3))
        
    return X, ys

def make_trefoil_knot(n_samples, angular_offset=0, noise=0.0, random_state=None):
    rng=default_rng(random_state)
    t=angular_offset+rng.random(size=n_samples)*2*np.pi

    xs=np.sin(t)+2*np.sin(2*t)
    ys=np.cos(t)-2*np.cos(2*t)
    zs=-np.sin(3*t)

    X=np.column_stack((xs, ys, zs))

    if noise:
        X+=rng.normal(loc=0.0, scale=noise, size=(n_samples, 3))

    return X, t
