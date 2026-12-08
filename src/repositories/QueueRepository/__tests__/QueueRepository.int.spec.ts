import { faker } from "@faker-js/faker/locale/en";
import { PlayerInQueue } from "../types";
import { QueueRepository } from "../QueueRepository";
import { BallChaserQueueBuilder } from "../../../../.jest/Builder";
import { PrismaClient } from "../../../prisma";
import { DateTime } from "luxon";
import { Team } from "../../../types/common";
import { LeaderboardRepository } from "../../LeaderboardRepository";
import { EventRepository } from "../../EventRepository";
import {
  createIntegrationTestPrismaClient,
  DEFAULT_TEST_EVENT_ID,
  ensureDefaultIntegrationEvent,
  resetIntegrationDatabase,
} from "../../../../.jest/integrationPrisma";

function verifyBallChasersAreEqual(expectedBallChaser: PlayerInQueue, actualBallChaser: PlayerInQueue): void {
  expect(actualBallChaser).not.toBeNull();
  expect(actualBallChaser?.id).toBe(expectedBallChaser.id);
  expect(actualBallChaser?.mmr).toBe(expectedBallChaser.mmr);
  expect(actualBallChaser?.name).toBe(expectedBallChaser.name);
  expect(actualBallChaser?.queueTime?.toISO()).toBe(expectedBallChaser.queueTime?.toISO());
  expect(actualBallChaser?.team).toBe(expectedBallChaser.team);
  expect(actualBallChaser?.isCap).toBe(expectedBallChaser.isCap);
}

let prisma: PrismaClient;
let eventId: number = DEFAULT_TEST_EVENT_ID;
let eventRepository: EventRepository;
let leaderboardRepository: LeaderboardRepository;
let queueRepository: QueueRepository;

beforeEach(async () => {
  jest.clearAllMocks();
  await resetIntegrationDatabase(prisma);
  await ensureDefaultIntegrationEvent(prisma, eventId);
  eventRepository = new EventRepository(prisma);
  leaderboardRepository = new LeaderboardRepository(prisma, eventRepository);
  queueRepository = new QueueRepository(prisma, leaderboardRepository);
});

beforeAll(async () => {
  prisma = createIntegrationTestPrismaClient();
  await prisma.$connect();
});

afterAll(async () => {
  await resetIntegrationDatabase(prisma);
  await prisma?.$disconnect();
});

async function manuallyAddBallChaserToQueue(ballChaser: PlayerInQueue) {
  await prisma.ballChaser.create({
    data: {
      id: ballChaser.id,
      name: ballChaser.name,
      queue: {
        create: {
          isCap: ballChaser.isCap,
          queueTime: ballChaser.queueTime.toISO()!,
          team: ballChaser.team,
        },
      },
      rank: {
        create: {
          mmr: ballChaser.mmr ?? 100,
          eventId,
        },
      },
    },
  });
}

describe("Queue Repository tests", () => {
  it("gets BallChaser using ID when BallChaser exists", async () => {
    const expectedBallChaser = BallChaserQueueBuilder.single();
    await manuallyAddBallChaserToQueue(expectedBallChaser);

    const actualBallChaser = await queueRepository.getBallChaserInQueue(expectedBallChaser.id);

    expect(actualBallChaser).not.toBeNull();
    verifyBallChasersAreEqual(expectedBallChaser, actualBallChaser!);
  });

  it("gets BallChaser from queue when they exist and is not on the Leaderboard", async () => {
    const expectedBallChaser = BallChaserQueueBuilder.single();

    await prisma.ballChaser.create({
      data: {
        id: expectedBallChaser.id,
        name: expectedBallChaser.name,
        queue: {
          create: {
            isCap: expectedBallChaser.isCap,
            queueTime: expectedBallChaser.queueTime.toISO()!,
            team: expectedBallChaser.team,
          },
        },
      },
    });

    const actualBallChaser = await queueRepository.getBallChaserInQueue(expectedBallChaser.id);

    expect(actualBallChaser).not.toBeNull();
    expect(actualBallChaser?.id).toEqual(expectedBallChaser.id);
    expect(actualBallChaser?.mmr).toEqual(100);
  });

  it("returns null when BallChaser does not exist with ID", async () => {
    const actualBallChaser = await queueRepository.getBallChaserInQueue(faker.string.uuid());
    expect(actualBallChaser).toBeNull();
  });

  it("retrieves all BallChasers in queue", async () => {
    const expectedBallChasers = BallChaserQueueBuilder.many(2).sort(
      (a, b) => a.queueTime.toMillis() - b.queueTime.toMillis()
    );

    await manuallyAddBallChaserToQueue(expectedBallChasers[0]);
    await manuallyAddBallChaserToQueue(expectedBallChasers[1]);

    const actualBallChasers = await queueRepository.getAllBallChasersInQueue();

    expect(actualBallChasers).toHaveLength(2);
    verifyBallChasersAreEqual(expectedBallChasers[0], actualBallChasers[0]);
    verifyBallChasersAreEqual(expectedBallChasers[1], actualBallChasers[1]);
  });

  it("removes BallChaser when found in queue", async () => {
    const mockBallChaser = BallChaserQueueBuilder.single();
    await manuallyAddBallChaserToQueue(mockBallChaser);

    await expect(queueRepository.removeBallChaserFromQueue(mockBallChaser.id)).resolves.not.toThrow();
    const count = await prisma.queue.count();
    expect(count).toBe(0);
  });

  it("no-ops when trying to remove BallChaser when not found in queue", async () => {
    await expect(queueRepository.removeBallChaserFromQueue(faker.string.uuid())).resolves.not.toThrow();
    const count = await prisma.queue.count();
    expect(count).toBe(0);
  });

  it("removes all BallChasers in queue", async () => {
    const expectedBallChaser1 = BallChaserQueueBuilder.single();
    await manuallyAddBallChaserToQueue(expectedBallChaser1);
    const expectedBallChaser2 = BallChaserQueueBuilder.single();
    await manuallyAddBallChaserToQueue(expectedBallChaser2);

    await expect(queueRepository.removeAllBallChasersFromQueue()).resolves.not.toThrow();
    const count = await prisma.queue.count();
    expect(count).toBe(0);
  });

  it("updates BallChaser when BallChaser is found", async () => {
    const mockBallChaser = BallChaserQueueBuilder.single();
    await manuallyAddBallChaserToQueue(mockBallChaser);
    const updatedBallChaser = BallChaserQueueBuilder.single({ id: mockBallChaser.id });

    await queueRepository.updateBallChaserInQueue({
      id: mockBallChaser.id,
      isCap: updatedBallChaser.isCap,
      queueTime: updatedBallChaser.queueTime,
      team: updatedBallChaser.team ?? undefined,
    });

    const playerInDb = await prisma.queue.findUnique({
      include: {
        player: true,
      },
      where: {
        playerId: updatedBallChaser.id,
      },
    });

    // should not change
    expect(playerInDb?.player.id).toEqual(mockBallChaser.id);
    expect(playerInDb?.player.name).toEqual(mockBallChaser.name);

    // should change
    expect(playerInDb?.isCap).toEqual(updatedBallChaser.isCap);
    expect(DateTime.fromJSDate(playerInDb?.queueTime!).toISO()).toEqual(updatedBallChaser.queueTime.toISO());
    expect(playerInDb?.team).toEqual(updatedBallChaser.team);
  });

  it("throws when player to update is not found", async () => {
    await expect(queueRepository.updateBallChaserInQueue({ id: faker.string.uuid() })).rejects.toThrow();
  });

  it("adds BallChaser to queue", async () => {
    const mockBallChaser = BallChaserQueueBuilder.single();

    await queueRepository.addBallChaserToQueue({
      id: mockBallChaser.id,
      name: mockBallChaser.name,
      queueTime: mockBallChaser.queueTime,
    });

    const playerInDb = await prisma.queue.findUnique({
      include: {
        player: true,
      },
      where: {
        playerId: mockBallChaser.id,
      },
    });

    expect(playerInDb?.player.id).toEqual(mockBallChaser.id);
    expect(playerInDb?.player.name).toEqual(mockBallChaser.name);
    expect(playerInDb?.isCap).toEqual(false);
    expect(DateTime.fromJSDate(playerInDb?.queueTime!).toISO()).toEqual(mockBallChaser.queueTime.toISO());
    expect(playerInDb?.team).toBeNull();
  });

  it("adds a queue row for an existing ballchaser who is not currently queued", async () => {
    const mockBallChaser = BallChaserQueueBuilder.single({ isCap: false, team: null });

    await prisma.ballChaser.create({
      data: {
        id: mockBallChaser.id,
        name: mockBallChaser.name,
      },
    });

    await queueRepository.addBallChaserToQueue({
      id: mockBallChaser.id,
      name: mockBallChaser.name,
      queueTime: mockBallChaser.queueTime,
    });

    const playerInDb = await prisma.queue.findUnique({
      include: {
        player: true,
      },
      where: {
        playerId: mockBallChaser.id,
      },
    });

    expect(playerInDb).not.toBeNull();
    expect(playerInDb?.player.name).toBe(mockBallChaser.name);
    expect(DateTime.fromJSDate(playerInDb?.queueTime!).toISO()).toBe(mockBallChaser.queueTime.toISO());
  });

  it("reorders the queue when a player's queue time is refreshed", async () => {
    const firstBallChaser = BallChaserQueueBuilder.single({
      id: "first",
      queueTime: DateTime.fromISO("2026-04-04T12:00:00.000Z"),
    });
    const secondBallChaser = BallChaserQueueBuilder.single({
      id: "second",
      queueTime: DateTime.fromISO("2026-04-04T12:05:00.000Z"),
    });
    await manuallyAddBallChaserToQueue(firstBallChaser);
    await manuallyAddBallChaserToQueue(secondBallChaser);

    await queueRepository.updateBallChaserInQueue({
      id: "first",
      queueTime: DateTime.fromISO("2026-04-04T12:10:00.000Z"),
    });

    const queue = await queueRepository.getAllBallChasersInQueue();

    expect(queue.map((player) => player.id)).toEqual(["second", "first"]);
  });
  describe("check if player is in queue", () => {
    it("player is in queue", async () => {
      const mockBallChaser = BallChaserQueueBuilder.single();
      await manuallyAddBallChaserToQueue(mockBallChaser);

      const playerInQueue = await queueRepository.isPlayerInQueue(mockBallChaser.id);

      expect(playerInQueue).toEqual(true);
    });
    it("player is not in queue", async () => {
      const mockBallChaser = BallChaserQueueBuilder.single();
      await manuallyAddBallChaserToQueue(mockBallChaser);

      const playerNotInQueue = await queueRepository.isPlayerInQueue(faker.string.uuid());

      expect(playerNotInQueue).toEqual(false);
    });
  });
  describe("check if player is team captain", () => {
    it("player is team captain", async () => {
      const mockBallChaser = BallChaserQueueBuilder.single({ team: Team.Blue, isCap: true });
      await manuallyAddBallChaserToQueue(mockBallChaser);

      const isCaptain = await queueRepository.isTeamCaptain(mockBallChaser.id, Team.Blue);

      expect(isCaptain).toEqual(true);
    });
    it("player is team captain but wrong team", async () => {
      const mockBlueCaptain = BallChaserQueueBuilder.single({ team: Team.Blue, isCap: true });
      await manuallyAddBallChaserToQueue(mockBlueCaptain);

      const isCaptain = await queueRepository.isTeamCaptain(mockBlueCaptain.id, Team.Orange);

      expect(isCaptain).toEqual(false);
    });
    it("player is team member but not captain", async () => {
      const mockBlueTeamMember = BallChaserQueueBuilder.single({ team: Team.Blue, isCap: false });
      await manuallyAddBallChaserToQueue(mockBlueTeamMember);

      const isCaptain = await queueRepository.isTeamCaptain(faker.string.uuid(), Team.Blue);

      expect(isCaptain).toEqual(false);
    });
  });
});
