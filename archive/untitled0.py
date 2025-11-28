#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 21:14:33 2025

@author: jongheonlee
"""

# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 15:28:02 2025

@author: Gao and Lee

Units:
- Cross sections: barns (1 barn = 1e-24 cm²)
- Number density: cm⁻³
- Macroscopic cross sections: cm⁻¹
- Energy: eV
- Distance: cm
"""

import sys
import os
import matplotlib
# 백엔드 설정 문제 해결 - TkAgg는 대부분의 시스템에서 작동
try:
    matplotlib.use('Qt5Agg')  # Spyder's default backend
except:
    print("Qt5Agg 백엔드를 사용할 수 없어 TkAgg로 대체합니다.")
    matplotlib.use('TkAgg')  # 대체 백엔드

import numpy as np
import matplotlib.pyplot as plt
import numpy.random as rand
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from collections import Counter
import logging
from scipy.constants import N_A  # 상수 가져오기를 상단으로 이동

# 대화형 모드 설정 - 오류 발생 시 처리
try:
    plt.ion()  # Enable interactive mode for Spyder
except:
    print("대화형 모드를 활성화할 수 없습니다.")

# Create results directory if it doesn't exist
results_dir = 'simulation_results'
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

# Set up logging - 간소화 (오류 발생 가능성 감소)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

# Constants for energy thresholds
THERMAL_ENERGY = 0.025  # eV, threshold energy for thermal neutrons
RESONANCE_LOWER = 1.0   # eV, lower bound for resonance region
RESONANCE_UPPER = 1000.0  # eV, upper bound for resonance region (1 keV)

# 핵심 물리적 상수 (핵질량은 소수점 이하까지 정확하게 설정)
U235_MolarMass = 235.0439
U238_MolarMass = 238.0508
fission_rate = 2.42  # 핵분열당 평균 방출 중성자 수

# Create DataFrame from table 10.2
columns = ["Nucleus", "Density (g/cm³)", "σ_f", "σ_c", "σ_a", "σ_s"]

# Fast neutron cross sections
df_U = pd.DataFrame(np.array([
                                ["235U", 18.7, 1, 0.09, 1.09, 4], 
                                ["238U", 18.9, 0.3, 0.07, 0.37, 5],
                                ["natU", 18.9, 4.17, 3.43, 7.60, 8.3]
                                ], dtype=object),
                    columns=columns).set_index("Nucleus")
df_U["σ_T"] = df_U["σ_a"] + df_U["σ_s"]
print("Fast neutron cross sections:")
print(df_U)

# Thermal neutron cross sections
df_U_thermal = pd.DataFrame(np.array([
                            ["235U", 18.7, 579, 101, 680, 10], 
                            ["238U", 18.9, 0, 2.72, 2.72, 8.3],
                            ["natU", 18.9, 4.17, 3.43, 7.60, 8.3]
                            ], dtype=object),
                columns=columns).set_index("Nucleus")
df_U_thermal["σ_T"] = df_U_thermal["σ_a"] + df_U_thermal["σ_s"]
print("\nThermal neutron cross sections:")
print(df_U_thermal)

# Resonance region cross sections (approximate values based on typical behavior)
df_U_resonance = pd.DataFrame(np.array([
                            ["235U", 18.7, 50, 150, 200, 8], 
                            ["238U", 18.9, 0.1, 50, 50.1, 7],
                            ["natU", 18.9, 4.0, 20, 24, 8]
                            ], dtype=object),
                columns=columns).set_index("Nucleus")
df_U_resonance["σ_T"] = df_U_resonance["σ_a"] + df_U_resonance["σ_s"]
print("\nResonance region cross sections (approximate):")
print(df_U_resonance)

#create dataframe from table 10.3
df_moderator = pd.DataFrame(np.array([
                                        ["H2O", 18.01, 1.0, 49.2, 0.66],
                                        ["D2O", 20.02, 1.1, 10.6, 0.001],
                                        ["Graphite", 12.01, 1.6, 4.7, 0.0045]
                                        ], dtype=object), 
                            columns=["Material", "M.Wt (g/mol)", "Density (g/cm³)", "σ_s", "σ_a"]).set_index("Material")
df_moderator["σ_T"] = df_moderator["σ_a"] + df_moderator["σ_s"]
print("\nModerator data:")
print(df_moderator)

# Create thermal moderator data (same as fast for now, but can be modified if needed)
df_moderator_thermal = df_moderator.copy()
df_moderator_resonance = df_moderator.copy()

def get_macro_sigma_total(N, energy_region):
    """
    Calculate macroscopic total cross section based on energy region
    
    Parameters:
    -----------
    N : np.array
        Array of number densities for each material
    energy_region : str
        'fast', 'thermal', or 'resonance'
    
    Returns:
    --------
    float
        Macroscopic total cross section (cm⁻¹)
    """
    if energy_region == 'fast':
        sigma_total = np.array([df_U.loc["235U","σ_T"], df_U.loc["238U","σ_T"], df_moderator.loc["Graphite","σ_T"]])
    elif energy_region == 'thermal':
        sigma_total = np.array([df_U_thermal.loc["235U","σ_T"], df_U_thermal.loc["238U","σ_T"], df_moderator_thermal.loc["Graphite","σ_T"]])
    else:  # resonance
        sigma_total = np.array([df_U_resonance.loc["235U","σ_T"], df_U_resonance.loc["238U","σ_T"], df_moderator_resonance.loc["Graphite","σ_T"]])
    
    return np.sum(N * sigma_total * 1e-24)  # Convert barns to cm²

def sphere_position(r, n):
    """
    Generate random positions within a sphere
    
    Parameters:
    -----------
    r : float
        Radius of the sphere (cm)
    n : int
        Number of positions to generate
    
    Returns:
    --------
    numpy.ndarray
        Array of positions (x, y, z)
    """
    # create a sample that each column represents x,y,z, randomly for each row
    # in order to create around n number of neutrons in sphere, the cube need to have n/pi*6 lines
    cube_sample = rand.uniform(-r, r, size=(int(n/np.pi*6+1), 3))
    
    in_sphere = np.where(cube_sample[:,0]**2 + 
                         cube_sample[:,1]**2 + 
                         cube_sample[:,2]**2 <= r**2)
    sphere_sample = cube_sample[in_sphere]
    
    # 결과가 충분하지 않으면 더 많은 샘플을 생성
    if len(sphere_sample) < n:
        more_samples = sphere_position(r, n - len(sphere_sample))
        sphere_sample = np.vstack((sphere_sample, more_samples))
    
    return sphere_sample[:n]  # n개만 반환

def cylinder_position(r, l, n):
    """
    Generate random positions within a cylinder
    
    Parameters:
    -----------
    r : float
        Radius of the cylinder (cm)
    l : float
        Length of the cylinder (cm)
    n : int
        Number of positions to generate
    
    Returns:
    --------
    numpy.ndarray
        Array of positions (x, y, z)
    """
    cuboid_sample = rand.uniform(np.array([-r, -r, -l/2]),
                                 np.array([r, r, l/2]),
                                 size=(int(n/np.pi*4+1), 3))
    in_cylinder = np.where(cuboid_sample[:,0]**2 + 
                           cuboid_sample[:,1]**2 <= r**2)
    cylinder_sample = cuboid_sample[in_cylinder]
    
    # 결과가 충분하지 않으면 더 많은 샘플을 생성
    if len(cylinder_sample) < n:
        more_samples = cylinder_position(r, l, n - len(cylinder_sample))
        cylinder_sample = np.vstack((cylinder_sample, more_samples))
    
    return cylinder_sample[:n]  # n개만 반환

def random_direction(n):
    """
    Generate random direction vectors using spherical coordinates
    
    Parameters:
    -----------
    n : int
        Number of vectors to generate
    
    Returns:
    --------
    tuple
        (x, y, z) components of unit vectors
    """
    phi = rand.uniform(0, 2*np.pi, n)
    cos_theta = rand.uniform(-1, 1, n)
    theta = np.arccos(cos_theta)
    
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    
    return x, y, z

def random_distance(l, n):
    """
    Generate random distances from exponential distribution
    
    Parameters:
    -----------
    l : float
        Mean free path (cm)
    n : int
        Number of distances to generate
    
    Returns:
    --------
    numpy.ndarray
        Array of distances
    """
    return rand.exponential(scale=l, size=n)

def random_1_step(last_position, mean_free_path):
    """
    Move neutrons one step in random directions
    
    Parameters:
    -----------
    last_position : numpy.ndarray
        Array of current positions
    mean_free_path : float
        Mean free path (cm)
    
    Returns:
    --------
    numpy.ndarray
        Array of new positions
    """
    size = len(last_position)
    new_position = np.array([last_position], dtype=float)[0]

    x, y, z = random_direction(size)
    distances = random_distance(mean_free_path, size)
    x_displacements = x * distances
    y_displacements = y * distances
    z_displacements = z * distances
        
    # add the displacements to the corresponding columns for x,y,z
    new_position[:,0] += x_displacements
    new_position[:,1] += y_displacements
    new_position[:,2] += z_displacements        
    
    return new_position

def calculate_energy_after_scatter(E_before, A):
    """
    Calculate neutron energy after elastic scattering
    
    Parameters:
    -----------
    E_before : float
        Neutron energy before collision (eV)
    A : float
        Mass number of target nucleus (H=1, C=12, U-235=235, etc.)
    
    Returns:
    --------
    float
        Neutron energy after collision (eV)
    """
    # Random scattering angle cosine (-1 to 1)
    cos_theta = rand.uniform(-1, 1)
    
    # E′=E×((A+1)^2/(A-1)^2+cos^2θ) formula
    alpha = ((A+1)**2)/((A-1)**2 + cos_theta**2)
    E_after = E_before * alpha
    
    return E_after

def determine_energy_region(energy):
    """
    Determine which energy region the neutron belongs to
    
    Parameters:
    -----------
    energy : float
        Neutron energy (eV)
    
    Returns:
    --------
    str
        'thermal', 'resonance', or 'fast'
    """
    if energy <= THERMAL_ENERGY:
        return 'thermal'
    elif energy <= RESONANCE_UPPER:
        return 'resonance'
    else:
        return 'fast'

def test_energy(n, A):
    """
    Test energy reduction by elastic scattering
    
    Parameters:
    -----------
    n : int
        Number of collisions
    A : float
        Mass number of target nucleus
    """
    x = np.arange(0, n)
    E = np.zeros(n)
    E[0] = 2e6  # Start with 2 MeV (2,000,000 eV)
    for i in range(1, n):
        E[i] = calculate_energy_after_scatter(E[i-1], A)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, E, '-o')
    plt.yscale('log')
    plt.axhline(y=THERMAL_ENERGY, color='r', linestyle='--', label=f'Thermal (<{THERMAL_ENERGY} eV)')
    plt.axhline(y=RESONANCE_UPPER, color='g', linestyle='--', label=f'Resonance (<{RESONANCE_UPPER} eV)')
    plt.title(f'Energy Reduction by Elastic Scattering (A={A})')
    plt.xlabel('Collision Number')
    plt.ylabel('Energy (eV)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    try:
        plt.show()
    except:
        print("그래프를 표시할 수 없습니다.")

def plot_validation_plots(r_values, cos_theta_values, phi_values):
    """
    Create validation plots for r³, cos(θ), and φ distributions
    
    Parameters:
    -----------
    r_values : np.array
        Array of r values
    cos_theta_values : np.array
        Array of cos(θ) values
    phi_values : np.array
        Array of φ values
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # r³ distribution
    axes[0].hist(r_values**3, bins=50, density=True, alpha=0.7, label='Simulation')
    axes[0].set_xlabel('r³ (cm³)')
    axes[0].set_ylabel('Density')
    axes[0].set_title('r³ Distribution')
    axes[0].grid(True, alpha=0.3)
    
    # cos(θ) distribution
    axes[1].hist(cos_theta_values, bins=50, density=True, alpha=0.7, label='Simulation')
    axes[1].set_xlabel('cos(θ)')
    axes[1].set_ylabel('Density')
    axes[1].set_title('cos(θ) Distribution')
    axes[1].grid(True, alpha=0.3)
    
    # φ distribution
    axes[2].hist(phi_values, bins=50, density=True, alpha=0.7, label='Simulation')
    axes[2].set_xlabel('φ (rad)')
    axes[2].set_ylabel('Density')
    axes[2].set_title('φ Distribution')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    try:
        plt.show()
    except:
        print("그래프를 표시할 수 없습니다.")

def whether_outside(new_position, shape, coeff):
    """
    Check if neutrons are outside the reactor volume
    
    Parameters:
    -----------
    new_position : numpy.ndarray
        Array of positions
    shape : str
        Shape of the reactor ('sphere' or 'cylinder')
    coeff : numpy.ndarray
        Shape parameters (radius for sphere, radius and length for cylinder)
    
    Returns:
    --------
    tuple
        (condition, all_outside)
        condition: boolean array indicating which neutrons are outside
        all_outside: boolean indicating if all neutrons are outside
    """
    if shape == "sphere":
        condition = (new_position[:,0]**2 + 
                     new_position[:,1]**2 +
                     new_position[:,2]**2) > coeff[0]**2
        return condition, np.all(condition)
    
    elif shape == "cylinder":
        condition = ((new_position[:,0]**2 + new_position[:,1]**2) > coeff[0]**2) | (np.abs(new_position[:,2]) > (coeff[1]/2))
        return condition, np.all(condition)
    
    # 알 수 없는 형태인 경우 모든 중성자가 반응기 외부에 있는 것으로 처리
    return np.ones(len(new_position), dtype=bool), True

def collision_result(df, N, macro_sigma_total_fast, macro_sigma_total_thermal, macro_sigma_total_resonance):
    """
    Determine neutron collision results (scattering, capture, fission)
    Apply different cross sections based on energy region
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing neutron data
    N : numpy.ndarray
        Array of number densities for each material
    macro_sigma_total_fast : float
        Total macroscopic cross section for fast neutrons
    macro_sigma_total_thermal : float
        Total macroscopic cross section for thermal neutrons
    macro_sigma_total_resonance : float
        Total macroscopic cross section for resonance region neutrons
    """
    for i in range(len(df)):
        # Check neutron energy region
        energy = df.iloc[i]['energy']
        energy_region = determine_energy_region(energy)
        df.iloc[i, df.columns.get_loc('energy_region')] = energy_region
        
        # Set cross sections based on energy region
        if energy_region == 'fast':
            # Fast neutron cross sections
            sigma_fission = np.array([df_U.loc["235U","σ_f"], df_U.loc["238U","σ_f"], 0])*1e-24
            macro_sigma_fission = np.sum(N * sigma_fission)
            
            sigma_scatter = np.array([df_U.loc["235U","σ_s"], df_U.loc["238U","σ_s"], df_moderator.loc["Graphite","σ_s"]])*1e-24
            macro_sigma_scatter = np.sum(N * sigma_scatter)
            
            sigma_capture = np.array([df_U.loc["235U","σ_c"], df_U.loc["238U","σ_c"], df_moderator.loc["Graphite","σ_a"]])*1e-24
            macro_sigma_capture = np.sum(N * sigma_capture)
            
            macro_sigma_total = macro_sigma_total_fast
            
        elif energy_region == 'resonance':
            # Resonance region cross sections
            sigma_fission = np.array([df_U_resonance.loc["235U","σ_f"], df_U_resonance.loc["238U","σ_f"], 0])*1e-24
            macro_sigma_fission = np.sum(N * sigma_fission)
            
            sigma_scatter = np.array([df_U_resonance.loc["235U","σ_s"], df_U_resonance.loc["238U","σ_s"], df_moderator_resonance.loc["Graphite","σ_s"]])*1e-24
            macro_sigma_scatter = np.sum(N * sigma_scatter)
            
            sigma_capture = np.array([df_U_resonance.loc["235U","σ_c"], df_U_resonance.loc["238U","σ_c"], df_moderator_resonance.loc["Graphite","σ_a"]])*1e-24
            macro_sigma_capture = np.sum(N * sigma_capture)
            
            macro_sigma_total = macro_sigma_total_resonance
            
        else:  # thermal
            # Thermal neutron cross sections
            sigma_fission = np.array([df_U_thermal.loc["235U","σ_f"], df_U_thermal.loc["238U","σ_f"], 0])*1e-24
            macro_sigma_fission = np.sum(N * sigma_fission)
            
            sigma_scatter = np.array([df_U_thermal.loc["235U","σ_s"], df_U_thermal.loc["238U","σ_s"], df_moderator_thermal.loc["Graphite","σ_s"]])*1e-24
            macro_sigma_scatter = np.sum(N * sigma_scatter)
            
            sigma_capture = np.array([df_U_thermal.loc["235U","σ_c"], df_U_thermal.loc["238U","σ_c"], df_moderator_thermal.loc["Graphite","σ_a"]])*1e-24
            macro_sigma_capture = np.sum(N * sigma_capture)
            
            macro_sigma_total = macro_sigma_total_thermal
        
        # Calculate reaction probabilities
        probability_bar_fission = macro_sigma_fission/macro_sigma_total
        probability_bar_capture = macro_sigma_capture/macro_sigma_total + probability_bar_fission
        
        # Determine collision outcome
        dice = rand.uniform()
        if dice <= probability_bar_fission:
            df.iloc[i, df.columns.get_loc('status')] = 'fission'
        elif dice <= probability_bar_capture:
            df.iloc[i, df.columns.get_loc('status')] = 'capture'
        else:
            df.iloc[i, df.columns.get_loc('status')] = 'scatter'
            
            # For scattered neutrons, determine collision nucleus
            if macro_sigma_scatter > 0:  # 0으로 나누기 방지
                nuclei_probabilities = N * sigma_scatter / macro_sigma_scatter
                nuclei_cumulative_prob = np.cumsum(nuclei_probabilities)
                
                dice_nuclei = rand.uniform()
                if dice_nuclei <= nuclei_cumulative_prob[0]:
                    # Collision with U-235
                    A = 235
                elif dice_nuclei <= nuclei_cumulative_prob[1]:
                    # Collision with U-238
                    A = 238
                else:
                    # Collision with Graphite (carbon)
                    A = 12
                
                # Calculate energy after scattering using updated formula
                old_energy = df.iloc[i]['energy']
                new_energy = calculate_energy_after_scatter(old_energy, A)
                df.iloc[i, df.columns.get_loc('energy')] = new_energy
                
                # Update energy region
                new_energy_region = determine_energy_region(new_energy)
                df.iloc[i, df.columns.get_loc('energy_region')] = new_energy_region
            else:
                # 산란 단면적이 0인 경우 에너지 변화 없음
                df.iloc[i, df.columns.get_loc('status')] = 'scatter'

def test_collision(n, N, macro_sigma_total_fast, macro_sigma_total_thermal, macro_sigma_total_resonance):
    """
    Test collision outcomes distribution
    
    Parameters:
    -----------
    n : int
        Number of neutrons to simulate
    N : numpy.ndarray
        Array of number densities for each material
    macro_sigma_total_fast : float
        Total macroscopic cross section for fast neutrons
    macro_sigma_total_thermal : float
        Total macroscopic cross section for thermal neutrons
    macro_sigma_total_resonance : float
        Total macroscopic cross section for resonance region neutrons
    """
    df = pd.DataFrame({
        'status': [np.nan] * n,
        'energy': [THERMAL_ENERGY] * n,  # Start with thermal energy
        'energy_region': ['thermal'] * n
    })

    collision_result(df, N, macro_sigma_total_fast, macro_sigma_total_thermal, macro_sigma_total_resonance)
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
    for bar, percentage, count in zip(bars, percentages, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                 f"{percentage:.1f}%\n({count})", 
                 ha='center', va='bottom', fontsize=10)

    # Add labels and title
    plt.xlabel("Event Type")
    plt.ylabel("Percentage (%)")
    plt.title("Percentage Distribution of Nuclear Events")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    try:
        plt.show()
    except:
        print("그래프를 표시할 수 없습니다.")

def process(df_neutron_walking, mean_free_path_fast, mean_free_path_thermal, mean_free_path_resonance, 
           shape, coeff, N, macro_sigma_total_fast, macro_sigma_total_thermal, macro_sigma_total_resonance):
    """
    Process neutron movement and collisions for one generation
    
    Parameters:
    -----------
    df_neutron_walking : pandas.DataFrame
        DataFrame containing neutron data
    mean_free_path_fast : float
        Mean free path for fast neutrons
    mean_free_path_thermal : float
        Mean free path for thermal neutrons
    mean_free_path_resonance : float
        Mean free path for resonance region neutrons
    shape : str
        Shape of the reactor ('sphere' or 'cylinder')
    coeff : numpy.ndarray
        Shape parameters (radius for sphere, radius and length for cylinder)
    N : numpy.ndarray
        Array of number densities for each material
    macro_sigma_total_fast : float
        Total macroscopic cross section for fast neutrons
    macro_sigma_total_thermal : float
        Total macroscopic cross section for thermal neutrons
    macro_sigma_total_resonance : float
        Total macroscopic cross section for resonance region neutrons
    
    Returns:
    --------
    tuple
        (current_position, step_taken, df_neutron_NoWalking)
        current_position: numpy.ndarray of final positions
        step_taken: int number of steps taken
        df_neutron_NoWalking: pandas.DataFrame of neutrons that stopped walking
    """
    step_taken = 0
    all_outside = False
    df_neutron_NoWalking = pd.DataFrame()
    
    while len(df_neutron_walking) != 0:
        # Separate neutrons by energy region
        df_fast = df_neutron_walking[df_neutron_walking['energy_region'] == 'fast']
        df_resonance = df_neutron_walking[df_neutron_walking['energy_region'] == 'resonance']
        df_thermal = df_neutron_walking[df_neutron_walking['energy_region'] == 'thermal']
        
        # Process each energy group
        if len(df_fast) > 0:
            current_position_fast = df_fast.iloc[:,0:3].to_numpy()
            new_position_fast = random_1_step(current_position_fast, mean_free_path_fast)
            df_fast.iloc[:,0:3] = new_position_fast
        
        if len(df_resonance) > 0:
            current_position_resonance = df_resonance.iloc[:,0:3].to_numpy()
            new_position_resonance = random_1_step(current_position_resonance, mean_free_path_resonance)
            df_resonance.iloc[:,0:3] = new_position_resonance
        
        if len(df_thermal) > 0:
            current_position_thermal = df_thermal.iloc[:,0:3].to_numpy()
            new_position_thermal = random_1_step(current_position_thermal, mean_free_path_thermal)
            df_thermal.iloc[:,0:3] = new_position_thermal
        
        # Combine back all neutrons
        frames = [df for df in [df_fast, df_resonance, df_thermal] if len(df) > 0]
        if frames:
            df_neutron_walking = pd.concat(frames, ignore_index=True)
        else:
            break
            
        # Check for neutrons that have left the volume
        current_position = df_neutron_walking.iloc[:,0:3].to_numpy()
        condition, all_outside = whether_outside(current_position, shape, coeff)
        df_neutron_walking['status'] = condition
        df_neutron_walking["status"] = df_neutron_walking["status"].replace({True: "outside", False: "inside"})
        
        # Add neutrons that left to the non-walking group
        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking, df_neutron_walking[df_neutron_walking['status'] == 'outside']], ignore_index=True)
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'inside']
        
        if len(df_neutron_walking) == 0:
            break
            
        # Determine collision outcomes for remaining neutrons
        collision_result(df_neutron_walking, N, macro_sigma_total_fast, macro_sigma_total_thermal, macro_sigma_total_resonance)
        
        # Add neutrons that were absorbed (fission or capture) to the non-walking group
        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking, df_neutron_walking[df_neutron_walking['status'].isin(['fission','capture'])]], ignore_index=True)
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'scatter']
        
        step_taken += 1
        if step_taken % 100 == 0:
            print(f"Step {step_taken}: {len(df_neutron_walking)} neutrons remaining")
        
    print(f"Generation completed in {step_taken} steps")
    return current_position, step_taken, df_neutron_NoWalking