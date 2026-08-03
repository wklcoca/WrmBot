'use strict';

// First-party streaming wrapper around the unmodified MIT replay Game.js.
// The MIT file remains the map/attack implementation.  This wrapper owns the
// versioned action-order decision and exposes both serialized and resolved
// order so replay provenance cannot accidentally conflate them.
const fs = require('fs');

if (process.argv.length !== 4) {
  throw new Error('usage: node replay_oracle.js GAME_JS REPLAY');
}

const Game = require(process.argv[2]);
const replay = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

function fail(reason, detail) {
  const suffix = detail === undefined ? '' : `: ${detail}`;
  throw new Error(`${reason}${suffix}`);
}

function validateReplay(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('invalid_replay_document');
  const supported = new Set([11, 13, 14, 15, 16, 18, 19]);
  if (!Number.isInteger(value.version) || !supported.has(value.version)) fail('unsupported_replay_version', value.version);
  if (!Number.isInteger(value.mapWidth) || value.mapWidth <= 0 ||
      !Number.isInteger(value.mapHeight) || value.mapHeight <= 0) fail('invalid_map_dimensions');
  for (const name of ['usernames', 'generals', 'mountains', 'cities', 'cityArmies', 'moves', 'afks']) {
    if (!Array.isArray(value[name])) fail('invalid_replay_field', name);
  }
  if (value.generals.length !== 2 || value.usernames.length !== 2) fail('not_two_player');
  if (value.teams !== undefined && value.teams !== null && value.teams !== false &&
      !(Array.isArray(value.teams) && value.teams.length === 2 && value.teams[0] !== value.teams[1])) {
    fail('teams_not_supported');
  }
  if (value.afks.length) fail('afk_not_supported');
  if (value.modifiers && value.modifiers.length) fail('unsupported_modifier_encoding');
  if (value.strongholds && value.strongholds.length) fail('unsupported_stronghold_encoding');
  if (value.generalTrades && value.generalTrades.length) fail('unsupported_general_trade_encoding');
  if (value.unknown_tail && value.unknown_tail.length) fail('unknown_replay_fields', 'unknown_tail');
  if (value.cities.length !== value.cityArmies.length) fail('city_army_length_mismatch');
  let previousTurn = -1;
  const seen = new Set();
  for (const move of value.moves) {
    if (!move || !Number.isInteger(move.index) || !Number.isInteger(move.start) ||
        !Number.isInteger(move.end) || !Number.isInteger(move.turn) ||
        ![0, 1, false, true].includes(move.is50)) fail('invalid_move');
    if (move.index < 0 || move.index >= value.generals.length || move.turn < 0) fail('invalid_move');
    if (move.turn < previousTurn) fail('moves_not_serialized_order');
    previousTurn = move.turn;
    const key = `${move.turn}:${move.index}`;
    if (seen.has(key)) fail('multiple_actions_same_turn', key);
    seen.add(key);
  }
}

validateReplay(replay);
const game = Game.createFromReplay(replay);
let moveIndex = 0;

function legacyOrder(turn, serialized) {
  const first = turn % 2 === 0 ? 0 : 1;
  const order = [first, 1 - first];
  for (const player of serialized) if (!order.includes(player)) order.push(player);
  return order;
}

function destination(move, width) {
  const row = Math.floor(move.start / width);
  const col = move.start % width;
  const endRow = Math.floor(move.end / width);
  const endCol = move.end % width;
  if (Math.abs(row - endRow) + Math.abs(col - endCol) !== 1) return null;
  return [endRow, endCol];
}

function priorityFlags(player, move, other) {
  if (!move) return { chase: false, defense: false, generalAttack: false, sourceArmies: 0 };
  const target = destination(move, replay.mapWidth);
  if (!target) return { chase: false, defense: false, generalAttack: false, sourceArmies: 0 };
  const targetIndex = move.end;
  const sourceIndex = move.start;
  const otherSource = other ? other.start : null;
  return {
    chase: otherSource === targetIndex,
    defense: game.map.tileAt(targetIndex) === player,
    generalAttack: game.generals.indexOf(targetIndex) >= 0 && game.map.tileAt(targetIndex) !== player,
    sourceArmies: game.map.armyAt(sourceIndex),
  };
}

function resolveOrder(turn, serialized, moves) {
  const fallback = legacyOrder(turn, serialized);
  if (replay.version <= 14) return fallback;
  const flags = [
    priorityFlags(0, moves[0], moves[1]),
    priorityFlags(1, moves[1], moves[0]),
  ];
  // The official 30.6.15 note says a mutual general trade becomes a tie in a
  // later update.  Without an explicit event adapter we cannot infer that
  // result from ordinary move records, so keep the deterministic old fallback
  // and let replay validation isolate event-bearing games above.
  if (flags[0].generalAttack && flags[1].generalAttack) return fallback;
  const rank = { [fallback[0]]: 0, [fallback[1]]: 1 };
  const phase = (flag) => flag.chase ? 0 : flag.defense ? 1 : flag.generalAttack ? 3 : 2;
  return [0, 1].sort((a, b) =>
    phase(flags[a]) - phase(flags[b]) ||
    flags[b].sourceArmies - flags[a].sourceArmies ||
    rank[a] - rank[b]
  );
}

function winner() {
  if (!game.isOver()) return -1;
  for (let i = 0; i < game.sockets.length; i++) {
    if (game.deaths.indexOf(game.sockets[i]) < 0) return i;
  }
  return -1;
}

while (!game.isOver() && game.turn <= 2000) {
  const turn = game.turn;
  const serializedOrder = [];
  const moves = {};
  while (
    moveIndex < replay.moves.length && replay.moves[moveIndex].turn <= turn
  ) {
    const move = replay.moves[moveIndex++];
    if (move.turn === turn && moves[move.index] === undefined) {
      moves[move.index] = move;
      serializedOrder.push(move.index);
    }
  }
  const resolvedOrder = resolveOrder(turn, serializedOrder, [moves[0], moves[1]]);
  for (const player of resolvedOrder) {
    const move = moves[player];
    if (move) game.handleAttack(move.index, move.start, move.end, move.is50);
  }
  game.update();
  process.stdout.write(JSON.stringify({
    turn: game.turn,
    armies: game.map._armies,
    ownership: game.map._map,
    winner: winner(),
    done: Boolean(game.isOver()),
    serialized_order: serializedOrder,
    resolved_order: resolvedOrder,
  }) + '\n');
}
