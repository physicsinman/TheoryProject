# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 15:28:02 2025

@author: Gao and Lee
"""


import numpy as np
import matplotlib.pyplot as plt
import numpy.random as rand
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from collections import Counter

# Constants to add
THERMAL_ENERGY = 0.025  # eV, threshold energy for thermal neutrons

# Create DataFrame from table 10.2
columns = ["Nucleus", "Density (g/cm³)", "σ_f", "σ_c", "σ_a", "σ_s"]

# Fast neutron cross sections
df_U = pd.DataFrame(np.array([
                                ["235U", 18.7, 1, 0.09, 1.09, 4], 
                                #["235U", 18.7, 579, 101, 680, 10],
                                ["238U", 18.9, 0.3, 0.07, 0.37, 5],
                                #["238U", 18.9, 0, 2.72, 2.72, 8.3],
                                ["natU", 18.9, 4.17, 3.43, 7.60, 8.3]
                                ], dtype=object),
                    columns=columns).set_index("Nucleus")
df_U["σ_T"] = df_U["σ_a"] + df_U["σ_s"]
print(df_U)

# Thermal neutron cross sections
df_U_thermal = pd.DataFrame(np.array([
                            ["235U", 18.7, 579, 101, 680, 10], 
                            ["238U", 18.9, 0, 2.72, 2.72, 8.3],
                            ["natU", 18.9, 4.17, 3.43, 7.60, 8.3]
                            ], dtype=object),
                columns=columns).set_index("Nucleus")
df_U_thermal["σ_T"] = df_U_thermal["σ_a"] + df_U_thermal["σ_s"]
print(df_U_thermal)

#create dataframe from table 10.3
df_moderator = pd.DataFrame(np.array([
                                        ["H2O", 18.01, 1.0, 49.2, 0.66],
                                        ["D2O", 20.02, 1.1, 10.6, 0.001],
                                        ["Graphite", 12.01, 1.6, 4.7, 0.0045]
                                        ], dtype=object), 
                            columns=["Material", "M.Wt (g/mol)", "Density (g/cm³)", "σ_s", "σ_a"]).set_index("Material")
df_moderator["σ_T"] = df_moderator["σ_a"] + df_moderator["σ_s"]
print(df_moderator)

# Create thermal moderator data (same as fast for now, but can be modified if needed)
df_moderator_thermal = df_moderator.copy()
print(df_moderator_thermal)

# constants
from scipy.constants import N_A
U235_MolarMass = 235
U238_MolarMass = 238
fission_rate = 2.42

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
    new_position = np.array([last_position],dtype = float)[0]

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

# Function to calculate energy reduction in elastic scattering
def calculate_energy_after_scatter(E_before, A, cos_theta):
    """
    Calculate neutron energy after elastic scattering
    
    Parameters:
    -----------
    E_before : float
        Neutron energy before collision (eV)
    A : float
        Mass number of target nucleus (H=1, C=12, U-235=235, etc.)
    cos_theta : float
        Cosine of scattering angle (between -1 and 1)
    
    Returns:
    --------
    float
        Neutron energy after collision (eV)
    """
    return E_before * np.exp(-2/(A + 2/3))

def test_energy(n,A):
    x = np.arange(0, n)
    E = np.zeros(n)
    E[0] = 2
    for i in range(1,n):
        E[i] = calculate_energy_after_scatter(E[i-1], A, 1)
    plt.plot(x,E)
    

def reactor_pure235_sphere(mass):
    density = df_U.loc['235U',"Density (g/cm³)"]
    r = (mass/density*3/4/np.pi)**(1/3)
    n = 10000
    initial_position = sphere_position(r, n)
    coeff = np.array([r])
    
    # Calculate using fast neutron cross sections
    N235 = density * N_A/U235_MolarMass
    N = np.array([N235, 0, 0])
    
    # Fast neutron cross sections
    macro_sigma_total_fast = df_U.loc["235U","σ_T"]*N235*1e-24
    mf_path_fast = 1/macro_sigma_total_fast
    
    # Thermal neutron cross sections
    macro_sigma_total_thermal = df_U_thermal.loc["235U","σ_T"]*N235*1e-24
    mf_path_thermal = 1/macro_sigma_total_thermal
    
    shape = 'sphere'
    return initial_position, shape, coeff, mf_path_fast, mf_path_thermal, N, macro_sigma_total_fast, macro_sigma_total_thermal

def reactor_setup_noInput(shape, U_info, moderator_info): # U_info, moderator_info are dataframe, with column name type and first row fraction
    
    if shape == "sphere":
        r = 10
        n = 3000
        initial_position = sphere_position(r, n)
        coeff = np.array([r])
    elif shape == "cylinder":
        r = 50
        l = 100
        n = 10000
        initial_position = cylinder_position(r, l, n)
        coeff = np.array([r,l]) # give the information about the cylinder
    else:
        print("invalid shape")
        return "error"
    
    #get info
    f_U235 = U_info.loc[0,'235U']
    f_U238 = U_info.loc[0,'238U']
    f_H2O = moderator_info.loc[0,'H2O']
    
    # suppose f is mass density ratio
    N235 = f_U235 * 18.7* N_A/U235_MolarMass
    N238 = f_U238 * 18.9* N_A/U238_MolarMass
    NH2O = f_H2O * 1* N_A/18.01
    N = np.array([N235,N238,NH2O])
    
    # Fast neutron cross sections
    sigma_total_fast = np.array([df_U.loc["235U","σ_T"],df_U.loc["238U","σ_T"],df_moderator.loc["H2O","σ_T"]])*1e-24
    macro_sigma_total_fast = np.sum(N*sigma_total_fast)
    mf_path_fast = 1/macro_sigma_total_fast
    
    # Thermal neutron cross sections
    sigma_total_thermal = np.array([df_U_thermal.loc["235U","σ_T"],df_U_thermal.loc["238U","σ_T"],df_moderator_thermal.loc["H2O","σ_T"]])*1e-24
    macro_sigma_total_thermal = np.sum(N*sigma_total_thermal)
    mf_path_thermal = 1/macro_sigma_total_thermal
    
    return initial_position, shape, coeff, mf_path_fast, mf_path_thermal, N, macro_sigma_total_fast, macro_sigma_total_thermal

def whether_outside(new_position,shape,coeff):
    if shape == "sphere":
        condition = (new_position[:,0]**2 + 
                     new_position[:,1]**2 +
                     new_position[:,2]**2) > coeff[0]**2
        return condition,np.all(condition)
    
    elif shape == "cylinder":
        condition = ((new_position[:,0]**2 + new_position[:,1]**2) > coeff[0]**2) | (np.abs(new_position[:,2])>(coeff[1]/2))
        return condition,np.all(condition)

# Modified collision_result function - considers energy and nucleus type
def collision_result(df, N, macro_sigma_total_fast, macro_sigma_total_thermal):
    """
    Determine neutron collision results (scattering, capture, fission)
    Apply different cross sections based on energy
    """
    for i in range(len(df)):
        # Check if neutron is fast or thermal
        is_fast = df.iloc[i]['energy'] > THERMAL_ENERGY
        
        if is_fast:
            # Fast neutron cross sections
            sigma_fission = np.array([df_U.loc["235U","σ_f"],df_U.loc["238U","σ_f"],0])*1e-24
            macro_sigma_fission = np.sum(N * sigma_fission)
            
            sigma_scatter = np.array([df_U.loc["235U","σ_s"],df_U.loc["238U","σ_s"],df_moderator.loc["H2O","σ_s"]])*1e-24
            macro_sigma_scatter = np.sum(N * sigma_scatter)
            
            sigma_capture = np.array([df_U.loc["235U","σ_c"],df_U.loc["238U","σ_c"],df_moderator.loc["H2O","σ_a"]])*1e-24
            macro_sigma_capture = np.sum(N * sigma_capture)
            
            macro_sigma_total = macro_sigma_total_fast
        else:
            # Thermal neutron cross sections
            sigma_fission_thermal = np.array([df_U_thermal.loc["235U","σ_f"],df_U_thermal.loc["238U","σ_f"],0])*1e-24
            macro_sigma_fission = np.sum(N * sigma_fission_thermal)
            
            sigma_scatter_thermal = np.array([df_U_thermal.loc["235U","σ_s"],df_U_thermal.loc["238U","σ_s"],df_moderator_thermal.loc["H2O","σ_s"]])*1e-24
            macro_sigma_scatter = np.sum(N * sigma_scatter_thermal)
            
            sigma_capture_thermal = np.array([df_U_thermal.loc["235U","σ_c"],df_U_thermal.loc["238U","σ_c"],df_moderator_thermal.loc["H2O","σ_a"]])*1e-24
            macro_sigma_capture = np.sum(N * sigma_capture_thermal)
            
            macro_sigma_total = macro_sigma_total_thermal
        
        probability_bar_fission = macro_sigma_fission/macro_sigma_total
        probability_bar_capture = macro_sigma_capture/macro_sigma_total + probability_bar_fission
        
        dice = rand.uniform()
        if dice <= probability_bar_fission:
            df.iloc[i, df.columns.get_loc('status')] = 'fission'
        elif dice <= probability_bar_capture:
            df.iloc[i, df.columns.get_loc('status')] = 'capture'
        else:
            df.iloc[i, df.columns.get_loc('status')] = 'scatter'
            
            # For scattered neutrons, determine collision nucleus
            nuclei_probabilities = N * sigma_scatter / macro_sigma_scatter if is_fast else N * sigma_scatter_thermal / macro_sigma_scatter
            nuclei_cumulative_prob = np.cumsum(nuclei_probabilities)
            
            dice_nuclei = rand.uniform()
            if dice_nuclei <= nuclei_cumulative_prob[0]:
                # Collision with U-235
                A = 235
            elif dice_nuclei <= nuclei_cumulative_prob[1]:
                # Collision with U-238
                A = 238
            else:
                # Collision with H2O (mainly hydrogen H=1)
                A = 18
            
            # Cosine of scattering angle (uniform distribution in lab frame)
            cos_theta = rand.uniform(-1, 1)
            
            # Calculate energy after scattering
            old_energy = df.iloc[i]['energy']
            new_energy = calculate_energy_after_scatter(old_energy, A, cos_theta)
            df.iloc[i, df.columns.get_loc('energy')] = new_energy
            
            # Update thermal vs fast status
            df.iloc[i, df.columns.get_loc('ifFast')] = new_energy > THERMAL_ENERGY

def test_collision(n):
    df = pd.DataFrame({'status': [np.nan] * n,'nan': [np.nan] * n})

    collision_result(df, N, macro_sigma_total_fast, macro_sigma_total_thermal)
    # Count occurrences of each event type
    event_counts = Counter(df['status'])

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
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{percentages}", 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add labels and title
    plt.xlabel("Event Type")
    plt.ylabel("Percentage (%)")
    plt.title("Percentage Distribution of Nuclear Events")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Show the plot
    plt.show()    

# Modified process function - applies different mean free paths based on energy
def process(df_neutron_walking, mean_free_path_fast, mean_free_path_thermal, shape, coeff, N, macro_sigma_total_fast, macro_sigma_total_thermal):
    step_taken = 0
    all_outside = False
    df_neutron_NoWalking = pd.DataFrame()
    
    while len(df_neutron_walking) != 0:
        # Apply different mean free paths based on neutron energy
        # Separate fast and thermal neutrons
        df_fast = df_neutron_walking[df_neutron_walking['ifFast'] == True]
        df_thermal = df_neutron_walking[df_neutron_walking['ifFast'] == False]
        
        # Process each group
        if len(df_fast) > 0:
            current_position_fast = df_fast.iloc[:,0:3].to_numpy()
            new_position_fast = random_1_step(current_position_fast, mean_free_path_fast)
            df_fast.iloc[:,0:3] = new_position_fast
        
        if len(df_thermal) > 0:
            current_position_thermal = df_thermal.iloc[:,0:3].to_numpy()
            new_position_thermal = random_1_step(current_position_thermal, mean_free_path_thermal)
            df_thermal.iloc[:,0:3] = new_position_thermal
        
        # Combine back
        df_neutron_walking = pd.concat([df_fast, df_thermal], ignore_index=True) if len(df_fast) > 0 and len(df_thermal) > 0 else (df_fast if len(df_fast) > 0 else df_thermal)
        
        if len(df_neutron_walking) == 0:
            break
            
        # Remaining processing (boundary check, etc.)
        current_position = df_neutron_walking.iloc[:,0:3].to_numpy()
        condition, all_outside = whether_outside(current_position, shape, coeff)
        df_neutron_walking['status'] = condition
        df_neutron_walking["status"] = df_neutron_walking["status"].replace({True: "outside", False: "inside"})
        
        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking, df_neutron_walking[df_neutron_walking['status'] == 'outside']], ignore_index=True)
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'inside']
        
        if len(df_neutron_walking) == 0:
            break
            
        # Call modified collision_result function
        collision_result(df_neutron_walking, N, macro_sigma_total_fast, macro_sigma_total_thermal)
        
        # Process neutrons that no longer walk
        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking, df_neutron_walking[df_neutron_walking['status'].isin(['fission','capture'])]], ignore_index=True)
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'scatter']
        
        step_taken += 1
        
    return current_position, step_taken, df_neutron_NoWalking

# Modified generate_children_neutron function - new neutrons always created with fast energy
def generate_children_neutron(df_neutron_last_generation, macro_sigma_total_fast, macro_sigma_total_thermal):
    '''
    Parameters
    ----------
    df_neutron_last_generation : pandas dataframe
        DESCRIPTION.

    Returns
    -------
    df_new_generation : pandas dataframe
        DESCRIPTION.l
    '''
    
    sigma_fission = np.array([df_U.loc["235U","σ_f"],df_U.loc["238U","σ_f"],0])*1e-24
    macro_sigma_fission = np.sum(N * sigma_fission)
    fission_p = macro_sigma_fission/macro_sigma_total_fast
    
    fission_df = df_neutron_last_generation[df_neutron_last_generation["status"] == 'fission']
    k = len(fission_df)/len(df_neutron_last_generation) * fission_rate
    #dk = fission_rate * np.sqrt(fission_p*(1-fission_p)/len(df_neutron_last_generation))
    dk = np.sqrt(1/len(fission_df) - 1/len(df_neutron_last_generation))
    
    generation_factor = len(df_neutron_last_generation)/len(fission_df) # this keeps the total number of each generation roughly the same
    
    # Set high energy for new neutrons
    df_new_generation = pd.DataFrame(columns = fission_df.columns)
    for i in range(len(fission_df)):
        position = fission_df.iloc[i,0:3].to_numpy()
        one_child_neutron = pd.DataFrame(columns = fission_df.columns)
        one_child_neutron.loc[0,one_child_neutron.columns[:3]] = position
        one_child_neutron.loc[0,'status'] = "inside"
        one_child_neutron.loc[0,'generation'] = fission_df.iloc[0,fission_df.columns.get_loc('generation')]+ 1
        
        # Always set new neutrons to fast energy (about 2 MeV = 2,000,000 eV)
        one_child_neutron.loc[0,'energy'] = 2e6  # 2 MeV
        one_child_neutron.loc[0,'ifFast'] = True
        
        # generate the decimal part of generation_factor by random number
        n = int(generation_factor)
        if rand.uniform(0,1) < (generation_factor %1):
            n +=1
        
        children_for_this_fission = pd.DataFrame([one_child_neutron.iloc[0].tolist()] * n, columns = one_child_neutron.columns)
        df_new_generation = pd.concat([df_new_generation,children_for_this_fission],ignore_index= True)
    return df_new_generation,k,dk


#step up the reactor
initial_position, shape, coeff, mf_path_fast, mf_path_thermal, N, macro_sigma_total_fast, macro_sigma_total_thermal = reactor_pure235_sphere(60000)
step_taken = 0
all_outside = False
new_position = np.array([initial_position])[0]

# Set all initial neutrons to thermal (according to problem description)
df_neutron_walking = pd.DataFrame(columns=["x","y",'z','status','generation','energy','ifFast'], index = range(len(new_position)))
df_neutron_walking['generation'] = np.zeros(len(df_neutron_walking))+1
df_neutron_walking['energy'] = np.zeros(len(df_neutron_walking))+  2  # fast energy
df_neutron_walking['ifFast'] = np.full(len(df_neutron_walking), True, dtype=bool)  # All fast 
df_neutron_walking.iloc[:,0:3] = new_position

# an data set contain every generation of neutron after walking to an end
df_neutron_total = pd.DataFrame()

# array of k, the proportion of the actual neutron radio of each generation
k_arr = np.array([])
dk_arr = np.array([])

g = 50 # generations
# do 50 generations
for i in range(g):
    new_position, step_taken, df_neutron_Nowalking = process(df_neutron_walking, mf_path_fast, mf_path_thermal, shape, coeff, N, macro_sigma_total_fast, macro_sigma_total_thermal)
    print('generation is ', np.mean(df_neutron_Nowalking['generation']))
    print("the steps taken is ",step_taken)
    
    #store this generation into df_neutron_total
    df_neutron_total = pd.concat([df_neutron_total, df_neutron_Nowalking],ignore_index= True)
    
    # generate the next generation
    df_neutron_walking,k,dk = generate_children_neutron(df_neutron_Nowalking, macro_sigma_total_fast, macro_sigma_total_thermal)
    k_arr = np.append(k_arr,k)
    dk_arr = np.append(dk_arr,dk)

df_fission_total = df_neutron_total[df_neutron_total['status'] == 'fission']

for i in range(1,g+1):
    
    sub_df_fission = df_fission_total[df_fission_total['generation']==i]
    sub_df_fission['r^2'] = sub_df_fission['x']**2 + sub_df_fission['y']**2
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(20, 20))  
    ax[0].hist(sub_df_fission["r^2"].to_numpy(),bins = 20,alpha = 0.6,label=f'generation {i+1}')
    ax[0].set_title(f'generation {i} r2')
    ax[1].hist(sub_df_fission['z'].to_numpy(),bins = 20,alpha = 0.6)
    ax[1].set_title(f'generation {i} z')
    plt.show()
plt.show()

x = range(1,g+1)
plt.errorbar(x,k_arr,yerr= dk_arr,fmt='o', capsize=5, capthick=2, linestyle='-', color='b', ecolor='r', label="k with Error")
plt.xlabel("generation")
plt.ylabel("k")
plt.title("k of different generations")
plt.legend()
plt.show()


# plot gen1 fission and gen2 total
gen1_f = df_fission_total[df_fission_total['generation'] == 1]
x = gen1_f["x"]
y = gen1_f["y"]
z = gen1_f["z"]
statuses = gen1_f["status"]
energies = gen1_f["energy"]  # Added to visualize energy

# Create color mapping based on energy
energy_colors = np.log10(energies) / np.log10(energies.max())  # Normalize to [0, 1]

# Create 3D scatter plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot with color based on energy
scatter = ax.scatter(x, y, z, c=energy_colors, alpha=0.6, marker='o', cmap='plasma')

# Labels and title
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_zlabel("Z Position")
ax.set_title("3D Scatter Plot of G1 Fission Neutrons (Color = Energy)")

# Add colorbar
cbar = plt.colorbar(scatter)
cbar.set_label("Log Energy (eV)")

# Show plot
plt.show()

# Plot for generation 2
gen2_t = df_neutron_total[df_neutron_total['generation'] == 2]
x = gen2_t["x"]
y = gen2_t["y"]
z = gen2_t["z"]
statuses = gen2_t["status"]
is_fast = gen2_t["ifFast"]  # Added to visualize fast vs thermal

# Assign colors based on status
status_colors = {
    "fission": "red",
    "capture": "blue",
    "scatter": "green",
    "outside": "black"
}

# Create marker based on fast/thermal
markers = ['o' if fast else 'x' for fast in is_fast]

# Convert status to color
colors = [status_colors[status] for status in statuses]

# Create 3D scatter plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Separate fast and thermal neutrons
for status in status_colors:
    # Plot fast neutrons
    mask_fast = (statuses == status) & (is_fast == True)
    if any(mask_fast):
        ax.scatter(x[mask_fast], y[mask_fast], z[mask_fast], 
                   c=status_colors[status], marker='o', alpha=0.6, 
                   label=f"{status} (fast)")
    
    # Plot thermal neutrons
    mask_thermal = (statuses == status) & (is_fast == False)
    if any(mask_thermal):
        ax.scatter(x[mask_thermal], y[mask_thermal], z[mask_thermal], 
                   c=status_colors[status], marker='x', alpha=0.6, 
                   label=f"{status} (thermal)")

# Labels and title
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_zlabel("Z Position")
ax.set_title("3D Scatter Plot of G2 Neutron Status (o=fast, x=thermal)")

# Legend
ax.legend()

# Show plot
plt.show()

# Plot for generation 30
gen30_t = df_neutron_total[df_neutron_total['generation'] == 30]
x = gen30_t["x"]
y = gen30_t["y"]
z = gen30_t["z"]
statuses = gen30_t["status"]
is_fast = gen30_t["ifFast"]
energies = gen30_t["energy"]

# Create 3D scatter plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot with both status color and energy size
for status in status_colors:
    # Scale point size based on energy
    sizes = np.log10(energies+1) * 10  # +1 to handle zero energies
    
    # Plot all neutrons with status color and energy size
    mask = (statuses == status)
    if any(mask):
        sc = ax.scatter(x[mask], y[mask], z[mask], 
                   c=status_colors[status], s=sizes[mask], alpha=0.6, 
                   label=status)

# Labels and title
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_zlabel("Z Position")
ax.set_title("3D Scatter Plot of G30 Neutrons (Size = Energy)")

# Legend
ax.legend()

# Show plot
plt.show()

# Add additional analysis plots
# Energy distribution by generation
plt.figure(figsize=(12, 8))

# Select a few generations to analyze
generations_to_plot = [1, 5, 10, 20, 30, 50]
colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']

for i, gen in enumerate(generations_to_plot):
    if gen <= g:  # Only plot generations that were simulated
        gen_data = df_neutron_total[df_neutron_total['generation'] == gen]
        if len(gen_data) > 0:
            plt.hist(np.log10(gen_data['energy']), bins=50, alpha=0.5, 
                     label=f'Gen {gen}', color=colors[i])

plt.xlabel('Log Energy (eV)')
plt.ylabel('Count')
plt.title('Energy Distribution by Generation')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Plot the proportion of thermal vs fast neutrons by generation
thermal_ratio = []
for gen in range(1, g+1):
    gen_data = df_neutron_total[df_neutron_total['generation'] == gen]
    if len(gen_data) > 0:
        thermal_count = len(gen_data[gen_data['ifFast'] == False])
        total_count = len(gen_data)
        thermal_ratio.append(thermal_count / total_count * 100)
    else:
        thermal_ratio.append(0)

plt.figure(figsize=(10, 6))
plt.plot(range(1, g+1), thermal_ratio, 'o-', color='blue')
plt.xlabel('Generation')
plt.ylabel('Thermal Neutrons (%)')
plt.title('Proportion of Thermal Neutrons by Generation')
plt.grid(True, alpha=0.3)
plt.show()

# Plot energy change by scattering events
# Take a sample of neutrons from 1st generation to follow
if 'scatter' in df_neutron_total['status'].values:
    # Find neutrons that scattered at least once
    scattered_neutrons = df_neutron_total[df_neutron_total['status'] == 'scatter']
    
    if len(scattered_neutrons) > 0:
        plt.figure(figsize=(10, 6))
        
        # Plot histogram of energies before and after scattering
        plt.hist(np.log10(scattered_neutrons['energy']), bins=40, alpha=0.7, 
                label='Energy After Scattering', color='green')
        
        # If we had the initial energy stored, we could compare
        # For now, assume all started at 2 MeV
        initial_energy = np.ones(len(scattered_neutrons)) * np.log10(2e6)
        plt.hist(initial_energy, bins=40, alpha=0.5, 
                label='Initial Energy (2 MeV)', color='red')
        
        plt.xlabel('Log Energy (eV)')
        plt.ylabel('Count')
        plt.title('Energy Change After Scattering')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

# Analyze and visualize the moderation efficiency
# Plot average number of scatterings needed to thermalize
# We'll need to track individual neutron histories for this
# This would require modifications to the main simulation loop

"""
# For now, let's analyze the spatial distribution of thermal vs fast neutrons
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Get last generation data for better statistics
last_gen = df_neutron_total[df_neutron_total['generation'] == g]

# Plot thermal neutrons
thermal = last_gen[~last_gen['ifFast']]
if len(thermal) > 0:
    ax.scatter(thermal['x'], thermal['y'], thermal['z'], c='blue', marker='o', 
               label='Thermal Neutrons', alpha=0.6, s=30)

# Plot fast neutrons
fast = last_gen[last_gen['ifFast']]
if len(fast) > 0:
    ax.scatter(fast['x'], fast['y'], fast['z'], c='red', marker='^', 
               label='Fast Neutrons', alpha=0.6, s=30)

ax.set_xlabel('X Position')
ax.set_ylabel('Y Position')
ax.set_zlabel('Z Position')
ax.set_title(f'Spatial Distribution of Thermal vs Fast Neutrons (Gen {g})')
ax.legend()
plt.show()

# Plot radial distribution of thermal vs fast neutrons
plt.figure(figsize=(10, 6))

# Calculate radial distance from center
last_gen['r'] = np.sqrt(last_gen['x']**2 + last_gen['y']**2 + last_gen['z']**2)

# Plot histograms
if len(thermal) > 0:
    plt.hist(thermal['r'], bins=30, alpha=0.6, label='Thermal Neutrons', color='blue')
if len(fast) > 0:
    plt.hist(fast['r'], bins=30, alpha=0.6, label='Fast Neutrons', color='red')

plt.xlabel('Distance from Center (cm)')
plt.ylabel('Count')
plt.title(f'Radial Distribution of Thermal vs Fast Neutrons (Gen {g})')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
"""
print("Simulation complete with energy dependence!")
print(f"Final multiplication factor k: {k_arr[-1]:.4f} ± {dk_arr[-1]:.4f}")
#print(f"Thermal neutrons: {np.sum(~last_gen['ifFast'])/len(last_gen)*100:.2f}% of total in final generation")