import numpy as np

theta = np.deg2rad(30.3)
center_3 =np.asarray([957.0081176757812, 454.37042236328125])
picture_center = np.asarray([961, 533])
pc = center_3 - picture_center
tt = np.array([158.8125,-18.8125])
t = tt - pc
R22=np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta),  np.cos(theta)]
])
t1 = R22 @ t.reshape(2,1)
t3 = t1 + pc.reshape(2,1)
print(t3)
cp = -1 * pc
t4 = R22.T @ cp.reshape(2,1)
t5 = t4 + pc.reshape(2,1)
print(t5)
a = np.array([4,79])
b = np.array([43,67])
print(np.degrees(np.arccos(np.dot(a,b)/(np.linalg.norm(a) * np.linalg.norm(b)))))
print(R22 @ tt.reshape(2,1) - R22 @ t5.reshape(2,1))
#[106.3125      56.18743896]
#[158.8125 -18.8125]