#activity arrays are (samples, neurons); headings are in radians

import numpy as np

#wrap an angle into -pi to pi
def wrap(angle):
    return (angle+np.pi)%(2*np.pi)-np.pi

#find each neuron's preferred heading from activity recorded at known headings
def preferred_headings(rates,theta_arr):
    return np.angle(np.dot(rates.T,np.exp(1j*theta_arr)))

#read the heading out of the activity (population vector)
def decode_heading(rates,pref):
    return np.angle(np.dot(rates,np.exp(1j*pref)))

#length of the population vector: near 1 for one clear bump, near 0 when activity is spread around the ring
def vector_length(rates,pref):
    return np.abs(np.dot(rates,np.exp(1j*pref)))/np.sum(rates,axis=-1)

#input to the neurons whose preferred heading is near center (same shape as vonmises_input in ring_model)
def tuned_input(pref,amp,width,center):
    return amp*np.exp((np.cos(pref-center)-1)/width**2)

#run PCA: returns the fraction of variance in each component and the activity projected on the first two
def ring_test(rates):
    centered=rates-rates.mean(axis=0)
    U,S,Vt=np.linalg.svd(centered,full_matrices=False)
    return S**2/np.sum(S**2),np.dot(centered,Vt[:2].T)

#compute the participation ratio (about how many linear directions the activity uses)
def dimensionality(rates):
    variance,proj=ring_test(rates)
    return 1/np.sum(variance**2)