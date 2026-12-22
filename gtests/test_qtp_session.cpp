#include <quoridor/rules/notation.hpp>
#include <quoridor/qtp/session.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <regex>
#include <semaphore>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

namespace quoridor
{
namespace
{

std::string run_script(std::string_view script)
{
    std::istringstream input{std::string(script)};
    std::ostringstream output;
    QtpSession session(output);
    for (std::string line; std::getline(input, line) && session.submit(line);)
    {
    }
    session.finish_input();
    session.run();
    return output.str();
}

constexpr std::string_view START_STATE =
    "ok size=9 players=2 walls=10 max_plies=0 ply=0 to_move=0 result=ongoing winner=- pawns=e1,e9 walls_left=10,10 distances=8,8 placed=- record=-\n";

TEST(Qtp, HandshakeDefaultStateIdleStopAndQuit)
{
    const std::string expected =
        "id name quoridor-engine\n"
        "id version 0.1.0\n"
        "option name player type combo default search var search var greedy var random\n"
        "option name seed type spin default 0 min 0 max 2147483647\n"
        "option name threads type spin default 1 min 1 max 1\n"
        "option name hash type spin default 16 min 1 max 256\n"
        "option name multipv type spin default 1 min 1 max 5\n"
        "ok\n" +
        std::string(START_STATE) + "ok\nok\n";
    EXPECT_EQ(run_script("\nqtp\nstate\nstop\nquit\nignored\n"), expected);
}

TEST(Qtp, LegalActionsInAsciiOrder)
{
    EXPECT_EQ(run_script("newgame size=3 walls=1\nlegal\n"),
              "ok\nok a1 a1h a1v a2h a2v b1h b1v b2 b2h b2v c1\n");
}

TEST(Qtp, PositionWallAndPassHistory)
{
    const auto output = run_script(
        "newgame walls=1 players=4 size=3\n"
        "position b1v b2 a1v c3\n"
        "state\n"
        "legal\n"
        "setoption player=greedy\n"
        "go depth=1\n"
        "play pass\n"
        "state\n"
        "undo\n"
        "legal\n"
        "position\n"
        "state\n");
    EXPECT_EQ(output,
              "ok\nok\n"
              "ok size=3 players=4 walls=1 max_plies=0 ply=4 to_move=0 result=ongoing winner=- pawns=b1,b2,b3,c3 walls_left=0,1,0,1 distances=2,2,2,2 placed=b1v,a1v record=b1v,b2,a1v,c3\n"
              "ok pass\nok\nbestmove pass\nok\n"
              "ok size=3 players=4 walls=1 max_plies=0 ply=5 to_move=1 result=ongoing winner=- pawns=b1,b2,b3,c3 walls_left=0,1,0,1 distances=2,2,2,2 placed=b1v,a1v record=b1v,b2,a1v,c3,pass\n"
              "ok\nok pass\nok\n"
              "ok size=3 players=4 walls=1 max_plies=0 ply=0 to_move=0 result=ongoing winner=- pawns=b1,a2,b3,c2 walls_left=1,1,1,1 distances=2,2,2,2 placed=- record=-\n");
}

TEST(Qtp, GoDoesNotPlayAndTerminalStatesHaveNoLegalActions)
{
    const auto output = run_script(
        "newgame size=3 players=2 walls=0\n"
        "setoption player=greedy\n"
        "setoption seed=1234\n"
        "setoption threads=1\n"
        "setoption hash=1\n"
        "go movetime=10 depth=1 nodes=20\n"
        "state\n"
        "play b2\n"
        "go\n"
        "play b1\n"
        "state\n"
        "go\n"
        "legal\n"
        "undo\n"
        "state\n"
        "newgame players=4 max_plies=1 size=5\n"
        "play c2\n"
        "state\n"
        "go\n"
        "legal\n"
        "newgame\n"
        "state\n");
    const std::string expected =
        "ok\nok\nok\nok\nok\nbestmove b2\n"
        "ok size=3 players=2 walls=0 max_plies=0 ply=0 to_move=0 result=ongoing winner=- pawns=b1,b3 walls_left=0,0 distances=2,2 placed=- record=-\n"
        "ok\nbestmove b1\nok\n"
        "ok size=3 players=2 walls=0 max_plies=0 ply=2 to_move=- result=win winner=1 pawns=b2,b1 walls_left=0,0 distances=1,0 placed=- record=b2,b1\n"
        "error game over\nok\nok\n"
        "ok size=3 players=2 walls=0 max_plies=0 ply=1 to_move=1 result=ongoing winner=- pawns=b2,b3 walls_left=0,0 distances=1,2 placed=- record=b2\n"
        "ok\nok\n"
        "ok size=5 players=4 walls=5 max_plies=1 ply=1 to_move=- result=draw winner=- pawns=c2,a3,c5,e3 walls_left=5,5,5,5 distances=3,4,4,4 placed=- record=c2\n"
        "error game over\nok\nok\n" +
        std::string(START_STATE);
    EXPECT_EQ(output, expected);
}

TEST(Qtp, SeedRepeatsRandomChoices)
{
    const auto output = run_script(
        "newgame size=3 walls=1\n"
        "setoption player=random\n"
        "setoption seed=2718\n"
        "go\n"
        "go\n"
        "setoption seed=2718\n"
        "go\n"
        "go\n");
    EXPECT_TRUE(std::regex_match(output, std::regex(R"(ok\nok\nok\n(bestmove (?:a1|a1h|a1v|a2h|a2v|b1h|b1v|b2|b2h|b2v|c1)\nbestmove (?:a1|a1h|a1v|a2h|a2v|b1h|b1v|b2|b2h|b2v|c1)\n)ok\n\1)"))) << output;
}

TEST(Qtp, PrintsBoardWithWallEdges)
{
    EXPECT_EQ(run_script(
                  "newgame size=3 walls=1\n"
                  "position a1h b2h\n"
                  "show\n"),
              "ok\nok\n"
              "#   +---+---+---+\n"
              "# 3 | .   1   . |\n"
              "#   +   +---+---+\n"
              "# 2 | .   .   . |\n"
              "#   +---+---+   +\n"
              "# 1 | .   0   . |\n"
              "#   +---+---+---+\n"
              "#     a   b   c\n"
              "ok\n");
}

TEST(Qtp, StateUsesRulesDistancesForBothSeats)
{
    EXPECT_EQ(run_script("position e2 e8 e3h\nstate\n"),
              "ok\n"
              "ok size=9 players=2 walls=10 max_plies=0 ply=3 to_move=1 result=ongoing winner=- pawns=e2,e8 walls_left=9,10 distances=8,8 placed=e3h record=e2,e8,e3h\n");
}

TEST(Qtp, RejectsBadCommandsWithoutChangingPosition)
{
    const auto output = run_script(
        "newgame size=5 walls=0\n"
        "play c2\n"
        "xyz abc\n"
        "qtp extra\n"
        "newgame size\n"
        "newgame color=red\n"
        "newgame size=2\n"
        "newgame players=3\n"
        "newgame walls=21\n"
        "newgame max_plies=-1\n"
        "newgame size=3 size=9\n"
        "setoption\n"
        "setoption player=invalid\n"
        "setoption seed=-1\n"
        "setoption seed=2147483648\n"
        "setoption threads=2\n"
        "setoption hash=0\n"
        "setoption multipv=0\n"
        "setoption multipv=6\n"
        "setoption unknown=1\n"
        "position X\n"
        "position c2 c2\n"
        "play\n"
        "play F3\n"
        "play c5\n"
        "undo extra\n"
        "legal extra\n"
        "state extra\n"
        "go depth=0\n"
        "stop\n"
        "go depth=1 depth=2\n"
        "go movetime=0\n"
        "go nodes=18446744073709551616\n"
        "go pace=1\n"
        "go extra\n"
        "stop extra\n"
        "show extra\n"
        "quit extra\n"
        "state  extra\n"
        "state\t\n"
        "state\n"
        "undo\n"
        "undo\n");
    EXPECT_EQ(output,
              "ok\nok\n"
              "error unknown command xyz\n"
              "error bad arguments for qtp\n"
              "error expected key=value\n"
              "error unknown newgame key color\n"
              "error invalid size\n"
              "error invalid players\n"
              "error invalid walls\n"
              "error invalid max_plies\n"
              "error duplicate size\n"
              "error bad arguments for setoption\n"
              "error invalid player\n"
              "error invalid seed\n"
              "error invalid seed\n"
              "error invalid threads\n"
              "error invalid hash\n"
              "error invalid multipv\n"
              "error invalid multipv\n"
              "error unknown option unknown\n"
              "error illegal action X at ply 0\n"
              "error illegal action c2 at ply 1\n"
              "error bad arguments for play\n"
              "error illegal action F3\n"
              "error illegal action c5\n"
              "error bad arguments for undo\n"
              "error bad arguments for legal\n"
              "error bad arguments for state\n"
              "error invalid depth\n"
              "ok\n"
              "error duplicate depth\n"
              "error invalid movetime\n"
              "error invalid nodes\n"
              "error unknown go limit pace\n"
              "error expected key=value\n"
              "error bad arguments for stop\n"
              "error bad arguments for show\n"
              "error bad arguments for quit\n"
              "error expected single spaces between words\n"
              "error expected printable ASCII\n"
              "ok size=5 players=2 walls=0 max_plies=0 ply=1 to_move=1 result=ongoing winner=- pawns=c2,c5 walls_left=0,0 distances=3,4 placed=- record=c2\n"
              "ok\nerror nothing to undo\n");
}

TEST(Qtp, ReportsMateScoreWithOrderedInfoFields)
{
    const auto output = run_script(
        "newgame size=3 walls=0\n"
        "position b2\n"
        "go depth=1\n");
    EXPECT_TRUE(std::regex_match(output, std::regex(R"(ok\nok\ninfo depth 1 score win 1 nodes [0-9]+ nps [0-9]+ time [0-9]+ pv b1\nbestmove b1\n)"))) << output;
}

class InfoOutput final : public std::stringbuf
{
public:
    bool wait_for_info()
    {
        return m_info.try_acquire_for(std::chrono::seconds(2));
    }

private:
    int sync() override
    {
        if (!m_info_written && view().find("info depth ") != std::string_view::npos)
        {
            m_info_written = true;
            m_info.release();
        }
        return std::stringbuf::sync();
    }

    std::binary_semaphore m_info{0};
    bool m_info_written = false;
}; /* end class InfoOutput */

void check_interruption(std::string_view control, const std::string & final_lines)
{
    InfoOutput buffer;
    std::ostream output(&buffer);
    QtpSession session(output);
    ASSERT_TRUE(session.submit("go movetime=4000"));
    bool saw_info = false;
    bool accepts_more = false;
    const auto start = std::chrono::steady_clock::now();
    std::jthread reader([&]
                        {
        saw_info = buffer.wait_for_info();
        session.submit("state");
        accepts_more = session.submit(control);
        session.finish_input(); });
    session.run();
    reader.join();
    EXPECT_TRUE(saw_info);
    EXPECT_EQ(accepts_more, control == "stop");
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(2500));

    const auto transcript = buffer.str();
    const auto best = transcript.find("\nbestmove ");
    ASSERT_NE(best, std::string::npos) << transcript;
    const auto action_start = best + std::string_view("\nbestmove ").size();
    const auto end = transcript.find('\n', action_start);
    ASSERT_NE(end, std::string::npos) << transcript;
    EXPECT_NO_THROW(parse_action(std::string_view(transcript).substr(action_start, end - action_start), GameState::initial({})));
    EXPECT_EQ(transcript.substr(end + 1), final_lines);
}

TEST(Qtp, StopInterruptsActiveSearchBeforeQueuedCommands)
{
    check_interruption("stop", std::string(START_STATE));
}

TEST(Qtp, QuitInterruptsActiveSearchBeforeExit)
{
    check_interruption("quit", std::string(START_STATE) + "ok\n");
}

} /* end namespace */
} /* end namespace quoridor */
