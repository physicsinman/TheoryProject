# -*- coding: utf-8 -*-
"""
Created on Fri Mar  7 20:46:51 2025

@author: ASUS
"""

import numpy as np
import matplotlib.pyplot as plt
import numpy.random as rand
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from scipy.constants import N_A
from collections import Counter



# Create DataFrame from table 10.2
columns = ["Nucleus", "Density (g/cm³)", "σ_f", "σ_c", "σ_a", "σ_s"]

df_U = pd.DataFrame(np.array([
                                ["235U", 18.7, 579, 101, 680, 10],
                                ["238U", 18.9, 0, 2.72, 2.72, 8.3],
                                ["natU", 18.9, 4.17, 3.43, 7.60, 8.3]
                                ], dtype=object),
                    columns=columns).set_index("Nucleus")
df_U["σ_T"] = df_U["σ_a"] + df_U["σ_s"]
print(df_U)

#create dataframe from table 10.3


df_moderator = pd.DataFrame(np.array([
                                        ["H2O", 18.01, 1.0, 49.2, 0.66],
                                        ["D2O", 20.02, 1.1, 10.6, 0.001],
                                        ["Graphite", 12.01, 1.6, 4.7, 0.0045]
                                        ], dtype=object), 
                            columns=["Material", "M.Wt (g/mol)", "Density (g/cm³)", "σ_s", "σ_a"]).set_index("Material")
df_moderator["σ_T"] = df_moderator["σ_a"] + df_moderator["σ_s"]

print(df_moderator)

def sphere_position(r,n):
    # create a sample that each column represents x,y,z, randomly for each row
    # in order to create around n number of neutrons in sphere, the cube need to have n/pi*6 lines
    cube_sample = rand.uniform(-r,r,size=(int(n/np.pi*6+1),3))
    
    in_sphere = np.where(cube_sample[:,0]**2 + 
                         cube_sample[:,1]**2 + 
                         cube_sample[:,2]**2 <= r**2)
    sphere_sample = cube_sample[in_sphere]
    
    return sphere_sample

def cylinder_position(r,l,n):
    cuboid_sample = rand.uniform(np.array([-r,-r,-l/2]),
                                 np.array([r,r,l/2]),
                                 size = (int(n/np.pi*4+1),3))
    in_cylinder = np.where(cuboid_sample[:,0]**2 + 
                           cuboid_sample[:,1]**2 <= r**2)
    cylinder_sample = cuboid_sample[in_cylinder]
    
    return cylinder_sample

def random_direction(n):
    #created unit vector by using spherical polar coordinates with r =1
    phi = rand.uniform(0,2*np.pi,n)
    theta = rand.uniform(0,np.pi,n) # this will cause more direction concentrated in north and south pole
    # let c = cos theta, so that dc = sin theta d theta
    c = rand.uniform(-1,1,n)
    theta = np.arccos(c)
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return x,y,z

def random_distance(l,n):
    #create random distance from exponential distribution
    return rand.exponential(scale = l,size = n)

def random_1_step(last_position,mean_free_path):
    size = len(last_position)
    new_position = np.array([last_position])[0]

    x,y,z = random_direction(size)
    distances = random_distance(mean_free_path,size)
    x_displacements = x*distances
    y_displacements = y*distances
    z_displacements = z*distances
        
    # add the displacements to the corresponding columns for x,y,z
    new_position[:,0] += x_displacements
    new_position[:,1] += y_displacements
    new_position[:,2] += z_displacements        
    
    return new_position

def reactor_setup(shape, f_U235,f_U238,f_H2O,total_density):
    
    if shape == "sphere":
        r = float(input("enter radius: "))
        n = float(input("enter number of neutrons: "))
        initial_position = sphere_position(r, n)
        coeff = np.array([r])
        
        # Plot the original distribution
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(initial_position[:,0],initial_position[:,1],initial_position[:,2],
                   color = 'r',s = 5)
        plt.show()
        
        # attach a column of status (ex: fissioned, captured, scattered ...)
        
    elif shape == "cylinder":
        r = float(input("enter radius: "))
        l = float(input("enter lenghth: "))
        n = float(input("enter number of neutrons: "))
        initial_position = cylinder_position(r, l, n)
        coeff = np.array([r,l]) # give the information about the cylinder
        
        # Plot the original distribution
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(initial_position[:,0],initial_position[:,1],initial_position[:,2],
                   color = 'r',s = 5)
        plt.show()
    else:
        print("invalid shape")
        return "error"
    
    # suppose f is mass density ratio
    N235 = f_U235 * 18.7* N_A/235
    N238 = f_U238 * 18.9* N_A/238
    NH2O = f_H2O * 1* N_A/18.01
    N = np.array([N235,N238,NH2O])
    sigma_total = np.array([df_U.loc["235U","σ_T"],df_U.loc["238U","σ_T"],df_moderator.loc["H2O","σ_T"]])*1e-24
    
    mf_path = 1/(np.sum(N*sigma_total))
    return initial_position, shape,coeff, mf_path,N

def reactor_setup_noInput(shape, f_U235,f_U238,f_H2O,total_density):
    
    if shape == "sphere":
        r = 50
        n = 1000
        initial_position = sphere_position(r, n)
        coeff = np.array([r])
        
       
        
       
        
    elif shape == "cylinder":
        r = 50
        l = 100
        n = 1000
        initial_position = cylinder_position(r, l, n)
        coeff = np.array([r,l]) # give the information about the cylinder
        
        
    else:
        print("invalid shape")
        return "error"
    
    # suppose f is mass density ratio
    N235 = f_U235 * 18.7* N_A/235
    N238 = f_U238 * 18.9* N_A/238
    NH2O = f_H2O * 1* N_A/18.01
    N = np.array([N235,N238,NH2O])
    sigma_total = np.array([df_U.loc["235U","σ_T"],df_U.loc["238U","σ_T"],df_moderator.loc["H2O","σ_T"]])*1e-24
    
    mf_path = 1/(np.sum(N*sigma_total))
    return initial_position, shape,coeff, mf_path,N

def whether_outside(new_position,shape,coeff):
    if shape == "sphere":
        condition = (new_position[:,0]**2 + 
                     new_position[:,1]**2 +
                     new_position[:,2]**2) > coeff[0]**2
        return condition,np.all(condition)
    
    elif shape == "cylinder":
        condition = ((new_position[:,0]**2 + new_position[:,1]**2) > coeff[0]**2) | (np.abs(new_position[:,2])>(coeff[1]/2))
        return condition,np.all(condition)

def U235_reaction():
    p_reaction = rand.uniform(0,1)
    cross_sections = np.array(df_U.loc["235U"])
    cross_section_bounds = np.zeros(2)
    cross_section_bounds[0] = cross_sections[1]/cross_sections[-1] #the last is sigma_total
    cross_section_bounds[1] = cross_sections[2]/cross_sections[-1] + cross_section_bounds[0]
    if p_reaction < cross_section_bounds[0]: # fission
        return "fission"
    elif p_reaction >= cross_section_bounds[0] and p_reaction < cross_section_bounds[1]: #capture
        return "capture"
    else: #scatter
        return "scatter"

def test_U235(n):
    arr = np.full(n, "", dtype=object)
    for i in range(n):
        arr[i] = U235_reaction()
    # Count occurrences of each event type
    event_counts = Counter(arr)

    # Extract labels and counts
    labels = list(event_counts.keys())
    counts = list(event_counts.values())

    # Calculate total number of events
    total_events = sum(counts)

    # Convert counts to percentages
    percentages = [(count / total_events) * 100 for count in counts]

    # Create the bar chart with percentage on y-axis
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, percentages, color=['red', 'blue', 'green'])

    # Add text labels on top of bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{count}", 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add labels and title
    plt.xlabel("Event Type")
    plt.ylabel("Percentage (%)")
    plt.title("Percentage Distribution of Nuclear Events")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Show the plot
    plt.show()

def U238_reaction():
    p_reaction = rand.uniform(0,1)
    cross_sections = np.array(df_U.loc["238U"])
    cross_section_bounds = np.zeros(2)
    cross_section_bounds[0] = cross_sections[1]/cross_sections[-1] #the last is sigma_total
    cross_section_bounds[1] = cross_sections[2]/cross_sections[-1] + cross_section_bounds[0]
    if p_reaction < cross_section_bounds[0]: # fission
        return "fission"
    elif p_reaction >= cross_section_bounds[0] and p_reaction < cross_section_bounds[1]: #capture
        return "capture"
    else: #scatter
        return "scatter"

def test_U238(n):
    arr = np.full(n, "", dtype=object)
    for i in range(n):
        arr[i] = U238_reaction()
    # Count occurrences of each event type
    event_counts = Counter(arr)

    # Extract labels and counts
    labels = list(event_counts.keys())
    counts = list(event_counts.values())

    # Calculate total number of events
    total_events = sum(counts)

    # Convert counts to percentages
    percentages = [(count / total_events) * 100 for count in counts]

    # Create the bar chart with percentage on y-axis
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, percentages, color=['red', 'blue', 'green'])

    # Add text labels on top of bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{count}", 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add labels and title
    plt.xlabel("Event Type")
    plt.ylabel("Percentage (%)")
    plt.title("Percentage Distribution of Nuclear Events")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Show the plot
    plt.show()


def H2O_reaction():
    p_reaction = rand.uniform(0,1)
    cross_sections = np.array(df_moderator.loc["H2O"])
    cross_section_bound = cross_sections[-3]/cross_sections[-1]
    if p_reaction < cross_section_bound: # scatter
        return "scatter"
    else: #capture
        return "capture"
    
def test_H2O(n):
    arr = np.full(n, "", dtype=object)
    for i in range(n):
        arr[i] = H2O_reaction()
    # Count occurrences of each event type
    event_counts = Counter(arr)

    # Extract labels and counts
    labels = list(event_counts.keys())
    counts = list(event_counts.values())

    # Calculate total number of events
    total_events = sum(counts)

    # Convert counts to percentages
    percentages = [(count / total_events) * 100 for count in counts]

    # Create the bar chart with percentage on y-axis
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, percentages, color=['red', 'blue', 'green'])

    # Add text labels on top of bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{count}", 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add labels and title
    plt.xlabel("Event Type")
    plt.ylabel("Percentage (%)")
    plt.title("Percentage Distribution of Nuclear Events")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Show the plot
    plt.show()

def which_collision(df_neutron_info,N):    # N is the list of number density
   
    # get the bound for range 0,1, which region is for fuel component 1, for component 2, etc.
    bounds = np.zeros(len(N)-1)
    bounds[0] = N[0]/np.sum(N)
    for i in range(1,len(N)-1):
        bounds[i] = bounds[i-1] + N[i]/np.sum(N)
    for i in range(len(df_neutron_info)):
        p_collision_object = rand.uniform(0,1)
        if p_collision_object < bounds[0]: #U235
            df_neutron_info.iloc[i,-2] = U235_reaction()
        elif p_collision_object >= bounds[0] and p_collision_object < bounds[1]: # U238
            df_neutron_info.iloc[i,-2] = U238_reaction()
        else:
            df_neutron_info.iloc[i,-2] = H2O_reaction()
            
def test_which_collision(df,n,N):
    
    # df = pd.DataFrame(columns=["status"])
    bounds = np.zeros(len(N)-1)
    bounds[0] = N[0]/np.sum(N)
    for i in range(1,len(N)-1):
        bounds[i] = bounds[i-1] + N[i]/np.sum(N)
    for i in range(n):
        p_collision_object = rand.uniform(0,1)
        if p_collision_object < bounds[0]: #U235
            df.iloc[i] = "U235"
        elif p_collision_object >= bounds[0] and p_collision_object < bounds[1]: # U238
           df.iloc[i] = "U238"
        else:
            df.iloc[i] = "H2O"
    '''
    # Count occurrences of each event type
    arr = df.iloc[:,0].to_numpy()
    event_counts = Counter(arr)

    # Extract labels and counts
    labels = list(event_counts.keys())
    counts = list(event_counts.values())

    # Calculate total number of events
    total_events = sum(counts)

    # Convert counts to percentages
    percentages = [(count / total_events) * 100 for count in counts]

    # Create the bar chart with percentage on y-axis
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, percentages, color=['red', 'blue', 'green'])

    # Add text labels on top of bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{count}", 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add labels and title
    plt.xlabel("Event Type")
    plt.ylabel("Percentage (%)")
    plt.title("Percentage Distribution of Nuclear Events")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Show the plot
    plt.show()
   ''' 

def process(df_neutron_walking,mean_free_path,shape,coeff,N):
    step_taken = 0
    all_outside = False
    df_neutron_NoWalking = pd.DataFrame()
    while len(df_neutron_walking) != 0:
        current_position = df_neutron_walking.iloc[:,0:3].to_numpy()
        new_position = random_1_step(current_position, mean_free_path)
        df_neutron_walking.iloc[:,0:3] = new_position
        
        #determine whether they are outside
        condition,all_outside = whether_outside(new_position, shape, coeff)
        df_neutron_walking['status'] = condition # store the status of inside as False, outside is True
        df_neutron_walking["status"] = df_neutron_walking["status"].replace({True: "outside", False: "inside"})#change the notation

        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking,df_neutron_walking[df_neutron_walking['status'] == 'outside']]) #take the true(outside) into nowalking data frame 
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'inside']
        
        which_collision(df_neutron_walking, N)
        
        # move the captured and outside neutrons to nowalking dataframe
        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking,df_neutron_walking[df_neutron_walking['status'].isin(['fission','capture'])]])
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'scatter']
        
        step_taken += 1
        
    return new_position,step_taken,df_neutron_NoWalking

def test_fission(number_n,number_collision,P_fission_perCollision, P_scatter_perCollision):
    N_walking = np.zeros(number_collision+1)
    N_walking[0] = number_n
    for i in range(1,len(N_walking)):
        N_walking[i] = N_walking[i-1] * P_scatter_perCollision
    N_fission = P_fission_perCollision * N_walking
    return np.sum(N_fission)

def generate_children_neutron(df_neutron_last_generation):
    '''
    

    Parameters
    ----------
    df_neutron_last_generation : pandas dataframe
        DESCRIPTION.

    Returns
    -------
    df_new_generation : pandas dataframe
        DESCRIPTION.

    '''
    fission_df = df_neutron_Nowalking[df_neutron_Nowalking["status"] == 'fission']
    
    generation_factor = len(df_neutron_last_generation)/len(fission_df) # this keeps the total number of each generation roughly the same
    
    df_new_generation = pd.DataFrame(columns = fission_df.columns)
    for i in range(len(fission_df)):
        position = fission_df.iloc[i,0:3].to_numpy()
        one_child_neutron = pd.DataFrame(columns = fission_df.columns)
        one_child_neutron.loc[0,one_child_neutron.columns[:3]] = position
        one_child_neutron.loc[0,'status'] = "inside"
        one_child_neutron.loc[0,'generation'] = fission_df.iloc[0,-1] + 1
        # generate the decimal part of generation_factor by random number
        n = int(generation_factor)
        if rand.uniform(0,1) < (generation_factor %1):
            n +=1
        
        children_for_this_fission = pd.DataFrame([one_child_neutron.iloc[0].tolist()] * n, columns = one_child_neutron.columns)
        df_new_generation = pd.concat([df_new_generation,children_for_this_fission],ignore_index= True)
    return df_new_generation

fission_p = 0.007 * 579/690
scatter_p = 0.007 * 10/690 + 0.993 * 8.3/11.02
n = 10 # number of generations

#step up the reactor
initial_position, shape,coeff, mf_path,N = reactor_setup_noInput("cylinder", 0.007, 0.993, 0, 18.9)
step_taken = 0
all_outside = False
new_position = np.array([initial_position])[0]
df_neutron_walking = pd.DataFrame(columns=["x","y",'z','status','generation'], index = range(len(new_position)))
df_neutron_walking['generation'] = np.zeros(len(df_neutron_walking))+1
df_neutron_walking.iloc[:,0:3] = new_position

# an data set contain every generation of neutron after walking to an end
df_neutron_total = pd.DataFrame()
# do 10 generations
for i in range(10):
    
    
    new_position,step_taken,df_neutron_Nowalking = process(df_neutron_walking,mf_path,shape,coeff,N)
    print('generation is ', np.mean(df_neutron_Nowalking['generation']))
    print("the steps taken is ",step_taken)
    
    #store this generation into df_neutron_total
    df_neutron_total = pd.concat([df_neutron_total, df_neutron_Nowalking],ignore_index= True)
    
    # generate the 2nd generation
    df_neutron_walking = generate_children_neutron(df_neutron_Nowalking)


    
    
