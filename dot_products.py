import numpy as np    # it is an unofficial standard to use np for numpy
import time


def my_dot(a, b):
    """
    Compute the dot product of two vectors
    

    Args:
    a (ndarray (n,)): input vector
    b (ndarray (n,)): input vector with same dimension as a

    returns : 
    w (scalar): 

    """
    x=0
    for i in range(a.shape[0]): 
        x = x + a[i] * b[i]
    return x 




a = np.array([1, 2, 3, 4]);
b = np.array([-1, 4, 3, 2]);

print(f"my_dot(a, b) = {my_dot(a, b)}")


#test  1 D 

a = np.array([1, 2, 3, 4])
b = np.array([-1, 4, 3, 2])
c = np.dot(a, b)

print(f"Numpy 1-D np.dot(a,b) = {c}, np.dot(a,b) = {c.shape} ")

c = np.dot(b,a); 
print(f"Numpy 1-D np.dot(b,a) = {c}, np.dot(b,a) = {c.shape} ")


print("--------------------------------> End of dot product test for 1 D vectors !!!! -------------------------------->")