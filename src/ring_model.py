import numpy as np

rng=np.random.default_rng()
N=256   #number of neurons
dx=2*np.pi/N
theta_arr=np.arange(N)*dx   #preferred heading of each neuron


def local_kernel(alpha=3,beta=20,D=0.1):
    #function to make the local kernel (nearest neighbor excitation, flat inhibition)
    K_arr=-beta*dx*np.ones(N)
    K_arr[0]=K_arr[0]+alpha-2*D/dx**2
    K_arr[1]=K_arr[1]+D/dx**2
    K_arr[N-1]=K_arr[N-1]+D/dx**2
    return K_arr


def global_kernel(J0=-0.2,J1=0.15):
    #function to make the global cosine kernel
    K_arr=J0+J1*np.cos(theta_arr)
    return K_arr


def weight_matrix(K_arr):
    #function to turn a kernel into the N x N connectivity matrix
    W_mat=np.zeros([N,N])
    for i in np.arange(N):
        for j in np.arange(N):
            W_mat[i,j]=K_arr[(i-j)%N]
    return W_mat


def vonmises_input(amp,width,center):
    #function to make a von Mises shaped input centered at a given heading
    kappa=1/width**2
    return amp*np.exp(kappa*(np.cos(theta_arr-center)-1))


def simulate(W_mat,f_zero,input_arr,T,dt=0.001,sigma=0):
    #function to run the network for time T with Euler steps and return activity over time (sigma sets the noise level)
    Tmax=int(T/dt)
    f_vs_t=np.zeros([N,Tmax])
    f_vs_t[:,0]=f_zero
    iter_arr=np.arange(Tmax-1)
    for t in iter_arr:
        drive=np.dot(W_mat,f_vs_t[:,t])+1+input_arr
        if sigma>0:
            drive=drive+sigma*rng.normal(0,1,N)
        f_vs_t[:,t+1]=f_vs_t[:,t]+dt*(-f_vs_t[:,t]+np.maximum(drive,0))
    return f_vs_t


def ring_states(W_mat,n_heading=36):
    #function to make a bump at each of n_heading headings and return the final activity for each
    heading_arr=np.arange(n_heading)*2*np.pi/n_heading
    f_mat=np.zeros([N,n_heading])
    for k in np.arange(n_heading):
        f_on=simulate(W_mat,np.zeros(N),vonmises_input(0.1,np.pi/8,heading_arr[k]),5)
        f_off=simulate(W_mat,f_on[:,f_on.shape[1]-1],np.zeros(N),20)
        f_mat[:,k]=f_off[:,f_off.shape[1]-1]
    return heading_arr,f_mat


def bump_position(f_arr):
    #function to find the bump center as the circular mean of activity
    return np.arctan2(np.sum(f_arr*np.sin(theta_arr)),np.sum(f_arr*np.cos(theta_arr)))