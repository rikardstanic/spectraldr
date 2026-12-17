import numpy as np
import math

# Rotations for 3D synthetic datasets.

def rotate_x(X, theta):
    theta=math.radians(theta)
    Rx=np.zeros((3,3))
    Rx[0,0]=1
    Rx[1,1]=np.cos(theta)
    Rx[1,2]=-np.sin(theta)
    Rx[2,1]=np.sin(theta)
    Rx[2,2]=np.cos(theta)
    return X@Rx.T

def rotate_y(X, theta):
    theta=math.radians(theta)
    Ry=np.zeros((3,3))
    Ry[0,0]=np.cos(theta)
    Ry[0,2]=np.sin(theta)
    Ry[1,1]=1
    Ry[2,0]=-np.sin(theta)
    Ry[2,2]=np.cos(theta)
    return X@Ry.T

def rotate_z(X, theta):
    theta=math.radians(theta)
    Rz=np.zeros((3,3))
    Rz[0,0]=np.cos(theta)
    Rz[0,1]=-np.sin(theta)
    Rz[1,0]=np.sin(theta)
    Rz[1,1]=np.cos(theta)
    Rz[2,2]=1
    return X@Rz.T

def rotate(X, theta_z, theta_y, theta_x):
    return rotate_x(rotate_y(rotate_z(X, theta_z), theta_y), theta_x)
