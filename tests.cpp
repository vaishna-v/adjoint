
#include <iostream>
#include <cassert>
#include "Tensor.h"

using namespace std;

int main()
{
    cout << "========== TENSOR TESTS ==========\n";

    // 1. Constructor and shape tests
    {
        Tensor a({1, 2, 3, 4});

        assert(a.size() == 4);
        assert(a.dim() == 1);
        assert(a.getShape() == vector<int>{4});

        Tensor b({1, 2, 3, 4, 5, 6}, {2, 3});

        assert(b.size() == 6);
        assert(b.dim() == 2);
        assert(b.getShape() == (vector<int>{2, 3}));

        cout << "[PASS] Constructor and shape\n";
    }

    // 2. Element access tests
    {
        Tensor a({1, 2, 3, 4});
        assert(a(0) == 1);
        assert(a(3) == 4);

        Tensor b({1, 2, 3, 4, 5, 6}, {2, 3});
        assert(b(0, 0) == 1);
        assert(b(1, 2) == 6);

        Tensor c({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2});
        assert(c(0, 0, 0) == 1);
        assert(c(1, 1, 1) == 8);

        cout << "[PASS] Element access\n";
    }

    // 3. Arithmetic tests
    {
        Tensor a({1, 2, 3, 4}, {2, 2});
        Tensor b({5, 6, 7, 8}, {2, 2});

        Tensor add = a + b;
        Tensor sub = b - a;
        Tensor mul = a * b;
        Tensor div = b / a;

        assert(add(0, 0) == 6);
        assert(add(1, 1) == 12);

        assert(sub(0, 0) == 4);
        assert(sub(1, 1) == 4);

        assert(mul(0, 0) == 5);
        assert(mul(1, 1) == 32);

        assert(div(0, 0) == 5);
        assert(div(1, 0) == 7.0f / 3.0f);

        cout << "[PASS] Arithmetic operations\n";
    }

    // 4. Matrix multiplication tests
    {
        Tensor a({1, 2, 3, 4, 5, 6}, {2, 3});
        Tensor b({7, 8, 9, 10, 11, 12}, {3, 2});

        Tensor c = matmul(a, b);

        assert(c.getShape() == (vector<int>{2, 2}));

        assert(c(0, 0) == 58);
        assert(c(0, 1) == 64);
        assert(c(1, 0) == 139);
        assert(c(1, 1) == 154);

        cout << "[PASS] Matrix multiplication\n";
    }

    // 5. Reshape tests
    {
        Tensor a({1, 2, 3, 4, 5, 6});

        a.reshape({2, 3});

        assert(a.getShape() == (vector<int>{2, 3}));
        assert(a(0, 0) == 1);
        assert(a(1, 2) == 6);

        cout << "[PASS] Reshape\n";
    }

    // 6. Transpose tests
    {
        Tensor a({1, 2, 3, 4, 5, 6}, {2, 3});

        Tensor b = a.transpose();

        assert(b.getShape() == (vector<int>{3, 2}));

        assert(b(0, 0) == 1);
        assert(b(0, 1) == 4);
        assert(b(1, 0) == 2);
        assert(b(1, 1) == 5);
        assert(b(2, 0) == 3);
        assert(b(2, 1) == 6);

        // Original tensor should remain unchanged
        assert(a.getShape() == (vector<int>{2, 3}));
        assert(a(0, 1) == 2);

        cout << "[PASS] Transpose\n";
    }

    // 7. Sum and mean tests
    {
        Tensor a({1, 2, 3, 4, 5, 6}, {2, 3});

        assert(a.getSum() == 21);
        assert(a.getMean() == 3.5f);

        cout << "[PASS] Sum and mean\n";
    }

    cout << "\n========== ALL TESTS PASSED ==========\n";

    return 0;
}
