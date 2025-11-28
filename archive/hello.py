import numpy as np
import matplotlib.pyplot as plt

def estimate_pi(n_points):
    # 원의 중심이 (0,0)이고 반지름이 1인 원 내부의 점들을 생성
    x = np.random.uniform(-1, 1, n_points)
    y = np.random.uniform(-1, 1, n_points)
    
    # 원점으로부터의 거리 계산
    distance = np.sqrt(x**2 + y**2)
    
    # 원 내부에 있는 점들의 개수 계산 (거리가 1 이하인 점들)
    points_inside_circle = np.sum(distance <= 1)
    
    # π 추정값 계산
    pi_estimate = 4 * points_inside_circle / n_points
    
    return pi_estimate, x, y, distance

# 시뮬레이션 실행
n_points = 10000
pi_estimate, x, y, distance = estimate_pi(n_points)

# 결과 시각화
plt.figure(figsize=(8, 8))
plt.scatter(x[distance <= 1], y[distance <= 1], c='blue', alpha=0.5, label='원 내부')
plt.scatter(x[distance > 1], y[distance > 1], c='red', alpha=0.5, label='원 외부')

# 단위 원 그리기
theta = np.linspace(0, 2*np.pi, 100)
plt.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=2)

plt.axis('equal')
plt.grid(True)
plt.legend()
plt.title(f'π 추정값: {pi_estimate:.6f}\n실제 π 값: {np.pi:.6f}')
plt.show()

print(f'추정된 π 값: {pi_estimate:.6f}')
print(f'실제 π 값: {np.pi:.6f}')
print(f'오차: {abs(pi_estimate - np.pi):.2e}')
