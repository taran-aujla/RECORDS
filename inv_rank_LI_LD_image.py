#Suppose each student is represented by: [Math, Physics, Programming, Attendance] have following data.

#{[80, 75, 90, 95], [70, 65, 80, 90], [90, 85, 95, 98], [60, 55, 70, 80], [85, 80, 92, 96]}

#(a) Compute vectors V1, V2, V3, V4 and assign all the vectors into the matrix and compute it inverse, rank of matrix?

#(b) Consider the vectors {[1,2,3], [2,4,6], [1,0,1]}, check these vectors are Linear independence or dependence?

#(c) Read an image of size 32 × 32, flatten the array into the vectors and fetch two 𝐶 5×1 columns vectors and make it orthogonal using Gram-Schmidt Orthogonalization method.

#a)---->
V1 = np.array([80, 75, 90, 95])
V2 = np.array([70, 65, 80, 90])
V3 = np.array([90, 85, 95, 98])
V4 = np.array([60, 55, 70, 80])
V5 = np.array([85, 80, 92, 96])

M = np.vstack([V1, V2, V3, V4, V5])
print(M)
print('Shape:', M.shape)
print('Rank :', np.linalg.matrix_rank(M))

try:
    np.linalg.inv(M)
except np.linalg.LinAlgError as e:
    print('Inverse of 5x4 matrix not possible:', e)

#b)--->
S = np.array([[1, 2, 3],
              [2, 4, 6],
              [1, 0, 1]]).T

r = np.linalg.matrix_rank(S)
print('Rank        :', r)
print('Determinant :', round(np.linalg.det(S), 6))
print('Vectors are linearly', 'INDEPENDENT' if r == S.shape[1] else 'DEPENDENT')

#c)--->
from PIL import Image
from sklearn.datasets import load_sample_image

def get_image_32(path=None):
    if path:
        img = Image.open(path)
    else:
        img = Image.fromarray(load_sample_image('china.jpg'))
    img = img.convert('L').resize((32, 32))
    return np.array(img, dtype=float)

I = get_image_32()
print('Shape:', I.shape, '| Min pixel:', I.min(), '| Max pixel:', I.max())

plt.imshow(I, cmap='gray')
plt.title('32 x 32 grayscale image')
plt.axis('off')
plt.show()

flat = I.flatten()
print('Length of flattened vector:', flat.size)

v1 = flat[0:5].reshape(5, 1)
v2 = flat[5:10].reshape(5, 1)
print('v1 =', v1.ravel())
print('v2 =', v2.ravel())
print('<v1,v2> before Gram-Schmidt =', (v1.T @ v2).item())

def gram_schmidt(V):
    U = []
    for v in V.T:
        u = v.astype(float).copy()
        for e in U:
            u -= np.dot(v, e) * e
        U.append(u / np.linalg.norm(u))
    return np.array(U).T

V = np.hstack([v1, v2])
E = gram_schmidt(V)
print('Orthonormal vectors (columns):\n', E)
print('<e1,e2> =', round(float(E[:, 0] @ E[:, 1]), 10))
print('||e1|| =', round(np.linalg.norm(E[:, 0]), 6), '  ||e2|| =', round(np.linalg.norm(E[:, 1]), 6))
print('E^T E =\n', E.T @ E)
