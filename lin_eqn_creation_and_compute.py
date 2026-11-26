#WAP to translate the marks of the Ram, Sham, Wilson in English, Punjabi, Mathematics into set of linear equations and compute it solutions.
A = np.array([[70, 80, 90],    # Ram
              [60, 75, 85],    # Sham
              [85, 65, 95]])   # Wilson
b = np.array([83, 77, 84])

print('rank(A)     =', np.linalg.matrix_rank(A))
print('rank([A|b]) =', np.linalg.matrix_rank(np.column_stack([A, b])))
print('det(A)      =', round(np.linalg.det(A), 3))
