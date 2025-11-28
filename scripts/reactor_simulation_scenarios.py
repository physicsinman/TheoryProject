#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 11 14:11:46 2025

@author: jongheonlee
"""

# -*- coding: utf-8 -*-
"""
원자로 중성자 시뮬레이션 코드
- 시나리오 1: 순수 U-235, 고속중성자
- 시나리오 2: 흑연-우라늄 혼합, 열중성자
"""

import numpy as np
import matplotlib.pyplot as plt
import numpy.random as rand
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from scipy.constants import N_A
from collections import Counter

# 글로벌 변수 설정
scenario = 1  # 1: 순수 U-235, 2: 흑연-우라늄 혼합
neutrons_per_fission = 2.42  # 시나리오 1: 고속 중성자에서 U-235 핵분열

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

def sphere_position(r, n):
    # create a sample that each column represents x,y,z, randomly for each row
    # in order to create around n number of neutrons in sphere, the cube need to have n/pi*6 lines
    cube_sample = rand.uniform(-r, r, size=(int(n/np.pi*6+1), 3))
    
    in_sphere = np.where(cube_sample[:,0]**2 + 
                         cube_sample[:,1]**2 + 
                         cube_sample[:,2]**2 <= r**2)
    sphere_sample = cube_sample[in_sphere]
    
    return sphere_sample

def cylinder_position(r, l, n):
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
    # let c = cos theta, so that dc = sin theta d theta (균일한 분포를 위함)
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

def reactor_setup(shape, f_U235, f_U238, f_H2O, total_density):
    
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
    return initial_position, shape, coeff, mf_path, N

def whether_outside(new_position, shape, coeff):
    if shape == "sphere":
        condition = (new_position[:,0]**2 + 
                     new_position[:,1]**2 +
                     new_position[:,2]**2) > coeff[0]**2
        return condition, np.all(condition)
    
    elif shape == "cylinder":
        condition = ((new_position[:,0]**2 + new_position[:,1]**2) > coeff[0]**2) | (np.abs(new_position[:,2])>(coeff[1]/2))
        return condition, np.all(condition)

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

def H2O_reaction():
    p_reaction = rand.uniform(0,1)
    cross_sections = np.array(df_moderator.loc["H2O"])
    cross_section_bound = cross_sections[-3]/cross_sections[-1]
    if p_reaction < cross_section_bound: # scatter
        return "scatter"
    else: #capture
        return "capture"

def graphite_reaction():
    p_reaction = rand.uniform(0,1)
    cross_sections = np.array(df_moderator.loc["Graphite"])
    cross_section_bound = cross_sections[-3]/cross_sections[-1]
    if p_reaction < cross_section_bound: # scatter
        return "scatter"
    else: #capture
        return "capture"

def which_collision(df_neutron_info, N):    # N is the list of number density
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
        elif scenario == 2: # 시나리오 2일 경우 흑연
            df_neutron_info.iloc[i,-2] = graphite_reaction()
        else: # 기본 물(H2O)
            df_neutron_info.iloc[i,-2] = H2O_reaction()

def process(df_neutron_walking, mean_free_path, shape, coeff, N):
    step_taken = 0
    all_outside = False
    df_neutron_NoWalking = pd.DataFrame()
    while len(df_neutron_walking) != 0:
        current_position = df_neutron_walking.iloc[:,0:3].to_numpy()
        new_position = random_1_step(current_position, mean_free_path)
        df_neutron_walking.iloc[:,0:3] = new_position
        
        #determine whether they are outside
        condition, all_outside = whether_outside(new_position, shape, coeff)
        df_neutron_walking['status'] = condition # store the status of inside as False, outside is True
        df_neutron_walking["status"] = df_neutron_walking["status"].replace({True: "outside", False: "inside"})#change the notation

        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking,df_neutron_walking[df_neutron_walking['status'] == 'outside']]) #take the true(outside) into nowalking data frame 
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'inside']
        
        which_collision(df_neutron_walking, N)
        
        # move the captured and outside neutrons to nowalking dataframe
        df_neutron_NoWalking = pd.concat([df_neutron_NoWalking,df_neutron_walking[df_neutron_walking['status'].isin(['fission','capture'])]])
        df_neutron_walking = df_neutron_walking[df_neutron_walking['status'] == 'scatter']
        
        step_taken += 1
        
    return new_position, step_taken, df_neutron_NoWalking

def generate_children_neutron(df_neutron_last_generation):
    '''
    핵분열로 생성된 새로운 중성자 생성
    '''
    fission_df = df_neutron_Nowalking[df_neutron_Nowalking["status"] == 'fission']
    
    df_new_generation = pd.DataFrame(columns = fission_df.columns)
    for i in range(len(fission_df)):
        position = fission_df.iloc[i,0:3].to_numpy()
        
        # 핵분열당 중성자 수 결정 (정수 부분)
        n_integer = int(neutrons_per_fission)
        
        # 정수 부분의 중성자 생성
        for j in range(n_integer):
            one_child_neutron = pd.DataFrame(columns = fission_df.columns)
            one_child_neutron.loc[0, one_child_neutron.columns[:3]] = position
            one_child_neutron.loc[0, 'status'] = "inside"
            one_child_neutron.loc[0, 'generation'] = fission_df.iloc[i,-1] + 1
            df_new_generation = pd.concat([df_new_generation, one_child_neutron], ignore_index=True)
        
        # 소수점 부분의 중성자를 확률적으로 생성
        fractional_part = neutrons_per_fission - n_integer
        if rand.uniform(0, 1) < fractional_part:
            one_child_neutron = pd.DataFrame(columns = fission_df.columns)
            one_child_neutron.loc[0, one_child_neutron.columns[:3]] = position
            one_child_neutron.loc[0, 'status'] = "inside"
            one_child_neutron.loc[0, 'generation'] = fission_df.iloc[i,-1] + 1
            df_new_generation = pd.concat([df_new_generation, one_child_neutron], ignore_index=True)
    
    return df_new_generation

def calculate_k(df_neutron_data):
    """
    중성자 증배계수(k) 계산
    """
    fissions = len(df_neutron_data[df_neutron_data["status"] == "fission"])
    absorptions = len(df_neutron_data[df_neutron_data["status"].isin(["fission", "capture"])])
    
    if absorptions > 0:
        k = fissions * neutrons_per_fission / absorptions
        std_error = k / np.sqrt(absorptions)  # 대략적인 통계 오차
    else:
        k = 0
        std_error = 0
    
    return k, std_error, absorptions, fissions

def setup_scenario1():
    """
    시나리오 1: 순수 U-235, 고속중성자
    반지름 10cm, 10,000 중성자 시작
    """
    global neutrons_per_fission
    neutrons_per_fission = 2.42  # 고속중성자 U-235 핵분열
    
    # U-235 고속중성자 단면적 설정 (barn)
    u235_fast = {
        "σ_f": 1.0,   # 핵분열 단면적
        "σ_c": 0.09,  # 포획 단면적
        "σ_s": 4.0    # 산란 단면적
    }
    u235_fast["σ_a"] = u235_fast["σ_f"] + u235_fast["σ_c"]
    u235_fast["σ_T"] = u235_fast["σ_a"] + u235_fast["σ_s"]
    
    # 원자로 설정
    r = 10.0  # 반지름 (cm)
    n = 10000  # 초기 중성자 수
    
    # 중성자 위치 생성
    initial_position = sphere_position(r, n)
    shape = "sphere"
    coeff = np.array([r])
    
    # 물질 구성 (순수 U-235)
    f_U235 = 1.0
    f_U238 = 0.0
    f_H2O = 0.0
    
    # 원자 수밀도 계산
    N235 = f_U235 * 18.7 * N_A/235
    N238 = 0
    NH2O = 0
    N = np.array([N235, N238, NH2O])
    
    # 핵단면적 임시 저장 (원래 값으로 복원하기 위함)
    orig_df_U = df_U.copy()
    
    # U-235 단면적 업데이트
    for key, value in u235_fast.items():
        df_U.at["235U", key] = value
    
    # 평균 자유 경로 계산
    sigma_total = np.array([u235_fast["σ_T"], 0, 0]) * 1e-24
    mf_path = 1/(np.sum(N*sigma_total))
    
    return initial_position, shape, coeff, mf_path, N, orig_df_U

def setup_scenario2():
    """
    시나리오 2: 600 부분 흑연, 0.016 부분 U-235, 0.984 부분 U-238
    반지름 200cm, 1,000 중성자 시작
    """
    global neutrons_per_fission
    neutrons_per_fission = 2.5  # 열중성자 U-235 핵분열
    
    # 원자로 설정
    r = 200.0  # 반지름 (cm)
    n = 1000  # 초기 중성자 수
    
    # 중성자 위치 생성
    initial_position = sphere_position(r, n)
    shape = "sphere"
    coeff = np.array([r])
    
    # 물질 비율 (부분 기준)
    total_parts = 600 + 0.016 + 0.984
    f_graphite = 600/total_parts
    f_U235 = 0.016/total_parts
    f_U238 = 0.984/total_parts
    
    # 원자 수밀도 계산
    N235 = f_U235 * 18.7 * N_A/235
    N238 = f_U238 * 18.9 * N_A/238
    Ngraphite = f_graphite * 1.6 * N_A/12  # 흑연 밀도 1.6 g/cm³
    N = np.array([N235, N238, Ngraphite])
    
    # 원래 데이터프레임 저장
    orig_df_U = df_U.copy()
    
    # 평균 자유 경로 계산을 위한 단면적
    sigma_U235 = df_U.loc["235U", "σ_T"] * 1e-24
    sigma_U238 = df_U.loc["238U", "σ_T"] * 1e-24
    sigma_graphite = df_moderator.loc["Graphite", "σ_T"] * 1e-24
    
    # 평균 자유 경로 계산
    mf_path = 1/(N235*sigma_U235 + N238*sigma_U238 + Ngraphite*sigma_graphite)
    
    return initial_position, shape, coeff, mf_path, N, orig_df_U

# 메인 시뮬레이션 코드
if __name__ == "__main__":
    # 시나리오 선택
    scenario = int(input("시나리오 선택 (1: 순수 U-235, 2: 흑연-우라늄 혼합): "))

    if scenario == 1:
        # 시나리오 1: 순수 U-235
        initial_position, shape, coeff, mf_path, N, orig_df_U = setup_scenario1()
        generations = 20
        title = "Pure U-235 (Fast Neutrons)"
    else:
        # 시나리오 2: 흑연-우라늄 혼합
        initial_position, shape, coeff, mf_path, N, orig_df_U = setup_scenario2()
        generations = 20
        title = "Graphite-Uranium Mix (Thermal Neutrons)"

    # 초기 중성자 시각화
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(initial_position[:,0], initial_position[:,1], initial_position[:,2],
              color='r', s=5)
    plt.title(f"Initial Neutron Distribution - {title}")
    plt.show()

    # 초기 중성자 설정
    df_neutron_walking = pd.DataFrame(columns=["x", "y", 'z', 'status', 'generation'], 
                                    index=range(len(initial_position)))
    df_neutron_walking['generation'] = np.zeros(len(df_neutron_walking)) + 1
    df_neutron_walking.iloc[:, 0:3] = initial_position

    # 전체 세대 중성자 데이터와 k 값
    df_neutron_total = pd.DataFrame()
    k_values = []
    absorptions_list = []
    fissions_list = []

    # 세대별 시뮬레이션
    for i in range(generations):
        print(f"Simulating generation {i+1}/{generations}")
        
        # 현재 세대 중성자 시뮬레이션
        new_position, step_taken, df_neutron_Nowalking = process(df_neutron_walking, 
                                                               mf_path, shape, coeff, N)
        
        # k 값 계산
        k, std_error, absorptions, fissions = calculate_k(df_neutron_Nowalking)
        k_values.append(k)
        absorptions_list.append(absorptions)
        fissions_list.append(fissions)
        
        print(f"  Steps taken: {step_taken}")
        print(f"  Absorptions: {absorptions}")
        print(f"  Fissions: {fissions}")
        print(f"  k = {k:.6f} ± {std_error:.6f}")
        
        # 결과 저장
        df_neutron_total = pd.concat([df_neutron_total, df_neutron_Nowalking], ignore_index=True)
        
        # 다음 세대 중성자 생성
        df_neutron_walking = generate_children_neutron(df_neutron_Nowalking)

    # 결과 분석
    first_k = k_values[0]
    avg_k_later = np.mean(k_values[10:])
    std_error_later = np.std(k_values[10:]) / np.sqrt(len(k_values[10:]))

    print("\nResults Summary:")
    print(f"Scenario: {title}")
    print(f"First generation k = {first_k:.6f}")
    print(f"Average k from 11th to {generations}th generation = {avg_k_later:.6f} ± {std_error_later:.6f}")

    # 원래 데이터프레임 복원
    df_U = orig_df_U.copy()

    # k 값 그래프
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, generations+1), k_values, 'o-', color='blue')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Critical (k=1)')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Generation')
    plt.ylabel('Neutron Multiplication Factor (k)')
    plt.title(f'k Values by Generation - {title}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 흡수 및 핵분열 수 그래프
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, generations+1), absorptions_list, width=0.4, label='Absorptions', color='blue', alpha=0.7)
    plt.bar([x + 0.4 for x in range(1, generations+1)], fissions_list, width=0.4, label='Fissions', color='red', alpha=0.7)
    plt.grid(True, alpha=0.3)
    plt.xlabel('Generation')
    plt.ylabel('Number of Events')
    plt.title(f'Absorptions and Fissions by Generation - {title}')
    plt.legend()
    plt.tight_layout()
    plt.show()