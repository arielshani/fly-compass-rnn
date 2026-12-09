#tools for testing the trained RNN in rnn.py; activity arrays are (samples, neurons); headings are in radians

import numpy as np
import torch
import rnn

#load the trained network (map_location lets weights saved on a GPU load on any computer)
def load_rnn(path):
    model=rnn.CompassRNN()
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    model.eval()
    return model

#cue the network at each of n_heading headings, wait a time settle with no input, and return the activity for each
@torch.no_grad()
def ring_states(model,n_heading=36,settle=2):
    heading_arr=np.arange(n_heading)*2*np.pi/n_heading
    theta=torch.tensor(heading_arr,dtype=torch.float32)
    inputs=torch.zeros(n_heading,rnn.N_prime+int(settle/rnn.dt),3)
    inputs[:,:rnn.N_prime,1]=theta.cos()[:,None]
    inputs[:,:rnn.N_prime,2]=theta.sin()[:,None]
    predicted,states=model(inputs)
    return heading_arr,states[:,-1,:].numpy()

#run the network for time T with no turning input (same update as CompassRNN.step); extra is added to each neuron's drive
#returns the activity over time and the heading the network reports
@torch.no_grad()
def simulate(model,h_zero,T,extra=None):
    h=torch.tensor(h_zero,dtype=torch.float32)[None,:]
    push=torch.zeros_like(h) if extra is None else torch.tensor(extra,dtype=torch.float32)[None,:]
    h_list=[]
    for t in np.arange(int(T/rnn.dt)):
        h=(1-model.alpha)*h+model.alpha*torch.relu(model.recurrent(h)+push)
        h_list.append(h)
    h_vs_t=torch.cat(h_list,dim=0)
    out=model.readout(h_vs_t)
    return h_vs_t.numpy(),torch.atan2(out[:,1],out[:,0]).numpy()
