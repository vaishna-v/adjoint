#include<iostream>

#include "Value.h"

int main()
{
    // TEST 1: Basic subtraction
    std::cout << "\n--- TEST 1: Subtraction ---\n";
    {
        Value a(10), b(4);
        Value result = a - b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 2: Negative subtraction result
    std::cout << "\n--- TEST 2: Negative Result ---\n";
    {
        Value a(3), b(8);
        Value result = a - b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 3: Basic division
    std::cout << "\n--- TEST 3: Division ---\n";
    {
        Value a(10), b(2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 4: Fractional division
    std::cout << "\n--- TEST 4: Fractional Division ---\n";
    {
        Value a(7), b(2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 5: Negative denominator
    std::cout << "\n--- TEST 5: Negative Denominator ---\n";
    {
        Value a(10), b(-2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 6: Negative numerator
    std::cout << "\n--- TEST 6: Negative Numerator ---\n";
    {
        Value a(-10), b(2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 7: Both negative
    std::cout << "\n--- TEST 7: Both Negative ---\n";
    {
        Value a(-10), b(-2);
        Value result = a / b;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 8: Chained operations
    std::cout << "\n--- TEST 8: Chained Operations ---\n";
    {
        Value a(20), b(5), c(3);

        Value result = (a - b) / c;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b << c;
    }

    // TEST 9: Shared node with division
    std::cout << "\n--- TEST 9: Shared Node ---\n";
    {
        Value a(6), b(3);

        Value x = a / b;
        Value result = x * x + x;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b;
    }

    // TEST 10: Complex expression
    std::cout << "\n--- TEST 10: Complex Expression ---\n";
    {
        Value a(12), b(3), c(4), d(2);

        Value x = a / b;
        Value y = c - d;
        Value result = x * y + a / c;

        result.backward();

        std::cout << result << '\n';
        std::cout << a << b << c << d;
    }

    return 0;
}


