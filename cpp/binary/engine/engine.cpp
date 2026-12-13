#include <quoridor/qtp/session.hpp>
#include <iostream>
#include <string>
#include <thread>

int main()
{
    quoridor::QtpSession session(std::cout, std::thread::hardware_concurrency(), 256);
    std::thread reader(
        [&session]
        {
            std::string line;
            while (std::getline(std::cin, line) && session.submit(line))
            {
            }
            session.finish_input();
        });
    session.run();
    reader.join();
}
