#W[i,j] is the weight from neuron j onto neuron i; angles are in radians

import numpy as np

#wrap an angle into -pi to pi
def wrap(angle):
    return (angle+np.pi)%(2*np.pi)-np.pi

#how sharply tuned each neuron is about heading, from 0 (not tuned) to 1 (one heading only)
def tuning_strength(rates,theta_arr):
    x=np.dot(rates.T,np.cos(theta_arr))
    y=np.dot(rates.T,np.sin(theta_arr))
    return np.sqrt(x**2+y**2)/np.sum(rates,axis=0)

#reorder the weight matrix so neurons go around the ring by preferred heading
def sort_by_preference(W,pref):
    order=np.argsort(pref)
    return W[np.ix_(order,order)],order

#average weight for each heading difference between two neurons
def weight_vs_offset(W,pref,n_bin=36,include_self=True):
    binwidth=2*np.pi/n_bin
    offset=wrap(pref[:,None]-pref[None,:])
    which=np.round(offset/binwidth).astype(int)%n_bin
    centers=wrap(np.arange(n_bin)*binwidth)
    keep=np.ones(W.shape,dtype=bool)
    if not include_self:
        np.fill_diagonal(keep,False)
    mean_arr=np.zeros(n_bin)
    sem_arr=np.zeros(n_bin)
    for b in np.arange(n_bin):
        vals=W[(which==b)&keep]
        mean_arr[b]=np.mean(vals)
        sem_arr[b]=np.std(vals)/np.sqrt(len(vals))
    order=np.argsort(centers)
    return centers[order],mean_arr[order],sem_arr[order]

#how much higher the weight is at zero difference than far away
def peak_height(centers,mean_arr,far=np.pi/2):
    peak=mean_arr[np.argmin(np.abs(centers))]
    far_mean=np.mean(mean_arr[np.abs(centers)>far])
    return peak-far_mean
