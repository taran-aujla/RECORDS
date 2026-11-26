from sklearn.datasets import load_diabetes
load_diabetes(as_frame=True).frame.to_csv('diabetes.csv', index=False)

df = pd.read_csv('diabetes.csv')
X = df.drop(columns='target').to_numpy()
print('shape:', X.shape)
r = np.linalg.matrix_rank(X)
print('rank =', r, '| number of columns =', X.shape[1])
print('Columns are', 'INDEPENDENT' if r == X.shape[1] else 'DEPENDENT')
