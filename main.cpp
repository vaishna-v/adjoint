#include <iostream>
#include <cassert>
#include "Tensor.h"

using namespace std;

void printTensor(const Tensor& t)
{
    cout << "Shape: { ";
    for(int x : t.getShape())
        cout << x << " ";
    cout << "}\n";

    if(t.dim() == 1)
    {
        for(int i = 0; i < t.size(); i++)
            cout << t(i) << " ";
        cout << "\n";
    }
    else if(t.dim() == 2)
    {
        int rows = t.getShape()[0];
        int cols = t.getShape()[1];

        for(int i = 0; i < rows; i++)
        {
            for(int j = 0; j < cols; j++)
                cout << t(i,j) << " ";
            cout << "\n";
        }
    }
    else if(t.dim() == 3)
    {
        int x = t.getShape()[0];
        int y = t.getShape()[1];
        int z = t.getShape()[2];

        for(int i = 0; i < x; i++)
        {
            cout << "Block " << i << ":\n";

            for(int j = 0; j < y; j++)
            {
                for(int k = 0; k < z; k++)
                    cout << t(i,j,k) << " ";
                cout << "\n";
            }
        }
    }
}

int main()
{
    // 1. 1D Tensor
    cout << "\n========== 1D TENSOR ==========\n";

    Tensor a({1, 2, 3, 4});

    printTensor(a);

    cout << "a(2): " << a(2) << "\n";


    // 2. 2D Tensor
    cout << "\n========== 2D TENSOR ==========\n";

    Tensor b({1, 2, 3, 4, 5, 6}, {2, 3});

    printTensor(b);

    cout << "b(1,2): " << b(1,2) << "\n";


    // 3. 3D Tensor
    cout << "\n========== 3D TENSOR ==========\n";

    Tensor c(
        {1, 2, 3, 4, 5, 6, 7, 8},
        {2, 2, 2}
    );

    printTensor(c);

    cout << "c(1,0,1): " << c(1,0,1) << "\n";


    // 4. Element-wise arithmetic
    cout << "\n========== ARITHMETIC ==========\n";

    Tensor x({1, 2, 3, 4}, {2, 2});
    Tensor y({5, 6, 7, 8}, {2, 2});

    cout << "\nAddition:\n";
    Tensor add = x + y;
    printTensor(add);

    cout << "\nSubtraction:\n";
    Tensor sub = y - x;
    printTensor(sub);

    cout << "\nMultiplication:\n";
    Tensor mul = x * y;
    printTensor(mul);

    cout << "\nDivision:\n";
    Tensor div = y / x;
    printTensor(div);


    // 5. Matrix multiplication
    cout << "\n========== MATRIX MULTIPLICATION ==========\n";

    Tensor m1({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor m2({7, 8, 9, 10, 11, 12}, {3, 2});

    Tensor matmulResult = m1.matmul(m1, m2);

    printTensor(matmulResult);


    // 6. Reshape
    cout << "\n========== RESHAPE ==========\n";

    Tensor r({1, 2, 3, 4, 5, 6});

    cout << "Before reshape:\n";
    printTensor(r);

    r.reshape({2, 3});

    cout << "\nAfter reshape:\n";
    printTensor(r);


    // 7. Transpose
    cout << "\n========== TRANSPOSE ==========\n";

    Tensor t({1, 2, 3, 4, 5, 6}, {2, 3});

    cout << "Before transpose:\n";
    printTensor(t);

    Tensor transposed = t.transpose();

    cout << "\nAfter transpose:\n";
    printTensor(transposed);


    // 8. Sum and Mean
    cout << "\n========== REDUCTIONS ==========\n";

    Tensor s({1, 2, 3, 4, 5, 6}, {2, 3});

    cout << "Sum: " << s.getSum() << "\n";
    cout << "Mean: " << s.getMean() << "\n";

    cout << "\n========== TESTS COMPLETED ==========\n";

    return 0;
}