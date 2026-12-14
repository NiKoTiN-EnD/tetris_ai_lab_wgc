"""Run the baseline autonomous agent in the local simulator."""

import argparse
import random
import time

from tetris_core import TetrisGame, best_move


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.0, help="Delay between placements (seconds)")
    parser.add_argument("--every", type=int, default=10, help="Print the board every N pieces")
    parser.add_argument("--no-lookahead", action="store_true", help="Disable next-piece search for faster simulation")
    args = parser.parse_args()

    summaries = []
    for game_no in range(args.games):
        game = TetrisGame(seed=args.seed + game_no)
        while not game.game_over:
            move = best_move(game.board, game.current_piece, None if args.no_lookahead else game.next_piece)
            if move is None:
                game.game_over = True
                break
            game.step(move)
            if args.every > 0 and game.pieces % args.every == 0:
                print(f"\n--- game {game_no + 1}, placement {game.pieces} ---")
                print(game.render())
            if args.delay:
                time.sleep(args.delay)

        summaries.append((game.score, game.lines, game.pieces, game.hard_drop_points, game.line_clear_points))
        print(f"\nGAME {game_no + 1} OVER: score={game.score}, lines={game.lines}, pieces={game.pieces}, "
              f"hard_drop_points={game.hard_drop_points}, line_points={game.line_clear_points}")
        print(game.render())

    avg_lines = sum(x[1] for x in summaries) / len(summaries)
    avg_pieces = sum(x[2] for x in summaries) / len(summaries)
    avg_score = sum(x[0] for x in summaries) / len(summaries)
    print(f"\nAVERAGE over {len(summaries)} game(s): score={avg_score:.1f}, lines={avg_lines:.1f}, pieces={avg_pieces:.1f}")


if __name__ == "__main__":
    main()
