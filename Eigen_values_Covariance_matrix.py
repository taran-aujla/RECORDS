n = 60
education  = np.random.randint(12, 23, n)
experience = np.clip(np.random.normal(8, 5, n), 0, 30).round(1)
age        = (education + 6 + experience + np.random.normal(0, 1.5, n)).round(0)
salary     = (1.2*education + 0.9*experience + np.random.normal(0, 3, n) - 8).round(2)

data = pd.DataFrame({'Education': education, 'Experience': experience,
                     'Age': age, 'Salary_LPA': salary})
data.to_csv('salary_education.csv', index=False)

df = pd.read_csv('salary_education.csv')
df.head()

X = df.to_numpy(dtype=float)
print('Data matrix shape:', X.shape)

C = np.cov(X, rowvar=False)

print(pd.DataFrame(C, index=df.columns, columns=df.columns).round(2))

Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
Cz = np.cov(Z, rowvar=False)

eigvals, eigvecs = np.linalg.eigh(Cz)
order = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]

print('Eigenvalues:', eigvals)
print('Check C v = lambda v:', np.allclose(Cz @ eigvecs[:, 0], eigvals[0] * eigvecs[:, 0]))

explained = eigvals / eigvals.sum()
print('Explained variance ratio:', explained.round(3))
print('Cumulative              :', np.cumsum(explained).round(3))

plt.bar(range(1, 5), explained, label='Individual')
plt.step(range(1, 5), np.cumsum(explained), where='mid', color='k', label='Cumulative')
plt.xlabel('Principal component')
plt.ylabel('Explained variance ratio')
plt.title('Scree plot')
plt.legend()
plt.show()

k = 2
W = eigvecs[:, :k]
Z_pca = Z @ W
print('Reduced data shape:', Z_pca.shape)
print(pd.DataFrame(W, index=df.columns, columns=['PC1', 'PC2']).round(3))

from sklearn.decomposition import PCA
pca = PCA(n_components=2).fit(Z)
print('scikit-learn explained variance ratio:', pca.explained_variance_ratio_.round(3))
print('Same projection (up to sign)?', np.allclose(abs(pca.transform(Z)), abs(Z_pca)))

plt.scatter(Z_pca[:, 0], Z_pca[:, 1], c=df['Salary_LPA'], cmap='viridis')
plt.colorbar(label='Salary (LPA)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Data after PCA (2 dimensions)')
plt.show()
