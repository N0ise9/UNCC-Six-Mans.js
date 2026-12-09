import {
  ButtonInteraction,
  ActionRowBuilder,
  BaseMessageOptions as MessageOptions,
  ButtonBuilder as MessageButton,
  ButtonStyle,
  EmbedField,
  EmbedBuilder as MessageEmbed,
  StringSelectMenuBuilder,
  StringSelectMenuOptionBuilder,
} from "discord.js";
import { ActiveMatchCreated } from "../../domain/match";
import { Team } from "../../types/common";
import { ColorCodes } from "../utils";
import { PlayerInQueue } from "../../repositories/QueueRepository/types";
import { CaptainDraftStep, formatMatchSizeLabel } from "../../runtime/sixMansRules";
import EmbedBuilder, { BaseEmbed } from "./EmbedBuilder";
import ButtonBuilder from "./ButtonBuilder";
import CustomButton, { ButtonCustomID, createVoteMatchSizeCustomId } from "./CustomButtons";
import { ActiveMatchTeams } from "../../repositories/ActiveMatchRepository/types";

export const enum MenuCustomID {
  BlueSelect = "blueSelect",
  OrangeSelect = "orangeSelect",
}

export default class MessageBuilder {
  private static readonly normIconURL =
    "https://raw.githubusercontent.com/N0ise9/UNCC-Six-Mans.js/main/media/norm_still.png";

  private static isDevEnvironment(): boolean {
    return process.env["ENVIRONMENT"] === "dev";
  }

  private static lowerTierVoteMarker(matchSize: number): string {
    if (matchSize >= 1 && matchSize <= 9) {
      return `${matchSize}\uFE0F\u20E3`;
    }

    if (matchSize === 10) {
      return "\uD83D\uDD1F";
    }

    if (matchSize === 11) {
      return "1\uFE0F\u20E31\uFE0F\u20E3";
    }

    return "";
  }

  static leaderboardMessage(leaderboardInfo: string[]): MessageOptions[] {
    const embeds = leaderboardInfo.map((content, index) => {
      const embedCtr = leaderboardInfo.length > 1 ? `(${index + 1}/${leaderboardInfo.length})` : "";

      return EmbedBuilder.leaderboardEmbed("```" + content + "```", `UNCC 6 Mans | Leaderboard ${embedCtr}`.trim());
    });

    return MessageBuilder.chunkEmbeds(embeds);
  }

  static queueStartupLoadingComponents(): Pick<MessageOptions, "components"> {
    return {
      components: [
        new ActionRowBuilder<ButtonBuilder>({
          components: [
            new MessageButton({
              customId: "queueStartupLoading",
              disabled: true,
              label: "Please Wait...",
              style: ButtonStyle.Secondary,
            }),
          ],
        }),
      ],
    };
  }

  static queueMessage(
    ballchasers: ReadonlyArray<Readonly<PlayerInQueue>>,
    targetPlayerCount: number,
    voteMatchSize: number | null = null
  ): MessageOptions {
    let embed;
    if (ballchasers.length == 0) {
      embed = EmbedBuilder.queueEmbed("Queue is Empty", "Click the green button to join the queue!");
    } else {
      const ballChaserList = ballchasers
        .map((ballChaser) => {
          // + 1 since it seems that joining the queue calculates to 59 instead of 60
          const queueTime = ballChaser.queueTime?.diffNow().as("minutes") ?? 0;
          return `<@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        })
        .join("\n");

      embed = EmbedBuilder.queueEmbed(
        `Current Queue: ${ballchasers.length}/${targetPlayerCount}`,
        "Click the green button to join the queue! \n\n" + ballChaserList
      );
    }

    const joinButton = new MessageButton({
      customId: ButtonCustomID.JoinQueue,
      label: "Join",
      style: ButtonStyle.Success,
    });

    const leaveButton = new MessageButton({
      customId: ButtonCustomID.LeaveQueue,
      label: "Leave",
      style: ButtonStyle.Danger,
    });

    const components = [joinButton, leaveButton];
    if (voteMatchSize !== null) {
      components.push(
        new MessageButton({
          customId: createVoteMatchSizeCustomId(voteMatchSize),
          label: `Vote ${formatMatchSizeLabel(voteMatchSize)}`,
          style: ButtonStyle.Primary,
        })
      );
    } else if (this.isDevEnvironment()) {
      components.push(new CustomButton({ customId: ButtonCustomID.FillTeam }));
      components.push(new CustomButton({ customId: ButtonCustomID.RemoveAll }));
    }

    return {
      components: [new ActionRowBuilder<ButtonBuilder>({ components })],
      embeds: [embed],
    };
  }

  static fullQueueMessage(ballchasers: ReadonlyArray<Readonly<PlayerInQueue>>, matchSize: number): MessageOptions {
    const embed = new MessageEmbed({
      color: ColorCodes.Green,
      thumbnail: { url: this.normIconURL },
    });
    const randomTeamsButton = new MessageButton({
      customId: ButtonCustomID.CreateRandomTeam,
      label: "Random (0)",
      style: ButtonStyle.Primary,
    });
    const pickCaptainsButton = new MessageButton({
      customId: ButtonCustomID.ChooseTeam,
      label: "Captains (0)",
      style: ButtonStyle.Primary,
    });
    const leaveButton = new MessageButton({
      customId: ButtonCustomID.LeaveQueue,
      label: "Leave",
      style: ButtonStyle.Danger,
    });
    const removeAllButton = new MessageButton({
      customId: ButtonCustomID.RemoveAll,
      label: "DEV: Remove All",
      style: ButtonStyle.Danger,
    });
    const ballChaserList = ballchasers
      .map((ballChaser) => {
        // + 1 since it seems that joining the queue calculates to 59 instead of 60
        const queueTime = ballChaser.queueTime?.diffNow().as("minutes") ?? 0;
        return `<@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
      })
      .join("\n");

    embed
      .setTitle(`${formatMatchSizeLabel(matchSize)} Queue is Full`)
      .setDescription("Vote for Captains or Random teams to get started! \n\n" + ballChaserList);

    return {
      components: this.isDevEnvironment()
        ? [
            new ActionRowBuilder<ButtonBuilder>({
              components: [pickCaptainsButton, randomTeamsButton, leaveButton, removeAllButton],
            }),
          ]
        : [new ActionRowBuilder<ButtonBuilder>({ components: [pickCaptainsButton, randomTeamsButton, leaveButton] })],
      embeds: [embed],
    };
  }

  static async activeMatchMessage(
    { blue, orange }: ActiveMatchCreated,
    mmrMultiplier = 1,
    companion = false
  ): Promise<MessageOptions> {
    //const embed = await EmbedBuilder.activeMatchEmbed({ blue, orange });
    const blueTeam: Array<string> = blue.players.map((player) => "<@" + player.id + ">");
    const orangeTeam: Array<string> = orange.players.map((player) => "<@" + player.id + ">");
    const activeMatchEmbed = new MessageEmbed({
      color: ColorCodes.DarkRed,
      fields: [
        { name: "🔷 Blue Team 🔷", value: blueTeam.join("\n") },
        { name: "🔶 Orange Team 🔶", value: orangeTeam.join("\n") },
      ],
      footer: { text: "Match ID · " + blue.players[0]!.matchId },
      thumbnail: { url: this.normIconURL },
      title: "Teams are set!",
    });

    let probability;
    let winner;
    if (blue.winProbability > orange.winProbability) {
      probability = blue.winProbability;
      winner = "Blue Team is";
    } else if (blue.winProbability < orange.winProbability) {
      probability = orange.winProbability;
      winner = "Orange Team is";
    } else {
      probability = "50";
      winner = "Both teams are";
    }

    const eventMultiplier = mmrMultiplier;
    const blueMMR = blue.mmrStake * eventMultiplier;
    const orangeMMR = orange.mmrStake * eventMultiplier;

    activeMatchEmbed.addFields({
      name: "MMR Stake & Probability Rating:\n",
      value:
        "🔷 Blue Team: \u00A0\u00A0\u00A0\u00A0\u00A0\u00A0\u00A0\u00A0**(+" +
        blueMMR.toString() +
        ")**\u00A0\u00A0**(-" +
        orange.mmrStake.toString() +
        ")** 🔷\n🔶 Orange Team:\u00A0\u00A0**(+" +
        orangeMMR.toString() +
        ")**\u00A0\u00A0**(-" +
        blue.mmrStake.toString() +
        ")** 🔶\n" +
        winner +
        " predicted to have a **" +
        probability +
        "%** chance of winning.",
    });

    if (eventMultiplier > 1) {
      activeMatchEmbed.addFields({
        name: "X" + eventMultiplier.toString() + " MMR Event!",
        value: "Winnings are multiplied by **" + eventMultiplier.toString() + "** for this match!",
      });
    }

    const reports = [...blue.players, ...orange.players].filter(p => p.reportedTeam != null);
    let reporting = "Use the buttons to report which team won the match.";
    let buttons = ButtonBuilder.activeMatchButtons();
    if (reports.length) {
      const winner = reports[0].reportedTeam;
      const matching = reports.filter(p => p.reportedTeam === winner);
      const team = winner === Team.Blue ? "Blue" : "Orange";
      if (matching.length !== reports.length) {
        reporting = "The saved reports disagree. Use the button for the team that won.";
      } else if (matching.some(p => p.team !== matching[0].team)) {
        reporting = `Both teams reported **${team}**. A player in this match can confirm using the ${team} button.`;
      } else {
        const other = matching[0].team === Team.Blue ? "Orange" : "Blue";
        reporting = `**${team}** was reported as the winner. A player from **${other}** must confirm the result.`;
      }
      buttons = this.winnerButtons(matching.length === reports.length ? winner : null);
    }
    activeMatchEmbed.addFields({ name: "Reporting", value: reporting });
    if (companion) activeMatchEmbed.addFields({
      name: "Series Gameplay",
      value: "When the linked players on both teams match the in-game roster, a paired companion can record stats " +
        "for everyone in this series. See the breakdown in `/rl analytics`.",
    });

    return {
      components: [ButtonBuilder.withCompanionLink(buttons, companion)],
      embeds: [activeMatchEmbed],
    };
  }

  static captainChooseMessage(draftStep: CaptainDraftStep, ballChasers: ReadonlyArray<PlayerInQueue>): MessageOptions {
    //Get Available Players and Map players
    const availablePlayers: Array<StringSelectMenuOptionBuilder> = [];
    const orangeTeam: Array<string> = [];
    const blueTeam: Array<string> = [];
    let captain = "";
    let playerName = "";
    const isBluePick = draftStep.team === Team.Blue;
    const embedColor = isBluePick ? Team.Blue : Team.Orange;

    ballChasers.forEach((player) => {
      if (player.team === Team.Blue) {
        if (player.isCap && isBluePick) {
          captain = `<@${player.id}>`;
          playerName = player.name;
        }
        blueTeam.push("<@" + player.id + ">");
      } else if (player.team === Team.Orange) {
        if (player.isCap && !isBluePick) {
          captain = `<@${player.id}>`;
          playerName = player.name;
        }
        orangeTeam.push("<@" + player.id + ">");
      } else {
        availablePlayers.push(
          new StringSelectMenuOptionBuilder({
            description: "MMR: " + player.mmr,
            label: player.name,
            value: player.id,
          })
        );
      }
    });

    const playerChoices = new StringSelectMenuBuilder();
    const pickCount = draftStep.picks;
    const playerWord = pickCount === 1 ? "player" : "players";
    playerChoices
      .setCustomId(isBluePick ? MenuCustomID.BlueSelect : MenuCustomID.OrangeSelect)
      .setPlaceholder(`${playerName || captain} choose ${pickCount} ${playerWord}`)
      .setMinValues(pickCount)
      .setMaxValues(pickCount);

    playerChoices.addOptions(availablePlayers);

    const embed = EmbedBuilder.captainsChooseEmbed(embedColor, captain).addFields([
      { name: "🔷 Blue Team 🔷", value: blueTeam.join("\n") },
      { name: "🔶 Orange Team 🔶", value: orangeTeam.join("\n") },
    ]);

    const components = [new ActionRowBuilder<ButtonBuilder>({ components: [playerChoices] })];
    if (this.isDevEnvironment()) {
      components.push(ButtonBuilder.breakMatchButtons());
    }
    return {
      components,
      embeds: [embed],
    };
  }

  static async voteBrokenQueueMessage(
    { blue, orange }: ActiveMatchCreated,
    brokenQueuePlayers: ActiveMatchTeams,
    brokenQueueVotes: number,
    mmrMultiplier = 1,
    companion = false
  ): Promise<MessageOptions> {
    const brokenHeart = "\uD83D\uDC94";
    const blueTeam = blue.players.map((player) => {
      const voter = brokenQueuePlayers.blueTeam.find((p) => p.id == player.id);
      if (voter) {
        return `<@${player.id}> ${brokenHeart}`;
      } else {
        return `<@${player.id}>`;
      }
    });
    const orangeTeam: Array<string> = orange.players.map((player) => {
      const voter = brokenQueuePlayers.orangeTeam.find((p) => p.id == player.id);
      if (voter) {
        return `<@${player.id}> ${brokenHeart}`;
      } else {
        return `<@${player.id}>`;
      }
    });
    const brokenQueueButton = new ButtonBuilder({
      customId: ButtonCustomID.BrokenQueue,
      label: "Broken Queue (" + brokenQueueVotes + ")",
      style: ButtonStyle.Danger,
    });
    const reportBlueWonButton = new CustomButton({
      customId: ButtonCustomID.ReportBlue,
    });
    const reportOrangeWonButton = new CustomButton({
      customId: ButtonCustomID.ReportOrange,
    });
    const activeMatchEmbed = new BaseEmbed({
      color: ColorCodes.DarkRed,
      fields: [
        { name: "🔷 Blue Team 🔷", value: blueTeam.join("\n") },
        { name: "🔶 Orange Team 🔶", value: orangeTeam.join("\n") },
      ],
      footer: { text: "Match ID · " + blue.players[0]!.matchId },
      title: "Teams are set!",
    });

    let probability;
    let winner;
    if (blue.winProbability > orange.winProbability) {
      probability = blue.winProbability;
      winner = "Blue Team is";
    } else if (blue.winProbability < orange.winProbability) {
      probability = orange.winProbability;
      winner = "Orange Team is";
    } else {
      probability = "50";
      winner = "Both teams are";
    }

    const eventMultiplier = mmrMultiplier;
    const blueMMR = blue.mmrStake * eventMultiplier;
    const orangeMMR = orange.mmrStake * eventMultiplier;

    activeMatchEmbed.addFields({
      name: "MMR Stake & Probability Rating:\n",
      value:
        "🔷 Blue Team: \u00A0\u00A0\u00A0\u00A0\u00A0\u00A0\u00A0\u00A0**(+" +
        blueMMR.toString() +
        ")**\u00A0\u00A0**(-" +
        orange.mmrStake.toString() +
        ")** 🔷\n🔶 Orange Team:\u00A0\u00A0**(+" +
        orangeMMR.toString() +
        ")**\u00A0\u00A0**(-" +
        blue.mmrStake.toString() +
        ")** 🔶\n" +
        winner +
        " predicted to have a **" +
        probability +
        "%** chance of winning.",
    });

    if (eventMultiplier != 1) {
      activeMatchEmbed.addFields({
        name: "X" + eventMultiplier.toString() + " MMR Event!",
        value: "Winnings are multiplied by **" + eventMultiplier.toString() + "** for this match!",
      });
    }

    activeMatchEmbed.addFields({ name: "Reporting", value: "Use the buttons to report which team won the match." });
    const components = [
      ButtonBuilder.withCompanionLink(
        new ActionRowBuilder<ButtonBuilder>({
          components: [brokenQueueButton, reportBlueWonButton, reportOrangeWonButton],
        }),
        companion
      ),
    ];

    return {
      components: components,
      embeds: [activeMatchEmbed],
    };
  }

  static voteMatchSizeMessage(
    ballchasers: ReadonlyArray<Readonly<PlayerInQueue>>,
    matchSize: number,
    voteCount: number,
    voterList: PlayerInQueue[],
    players: Map<string, number>
  ): MessageOptions {
    const embed = new MessageEmbed({
      color: ColorCodes.Green,
      thumbnail: { url: this.normIconURL },
    });
    const joinButton = new MessageButton({
      customId: ButtonCustomID.JoinQueue,
      label: "Join",
      style: ButtonStyle.Success,
    });
    const leaveButton = new MessageButton({
      customId: ButtonCustomID.LeaveQueue,
      label: "Leave",
      style: ButtonStyle.Danger,
    });
    const voteMatchSizeButton = new MessageButton({
      customId: createVoteMatchSizeCustomId(matchSize),
      label: `Vote ${formatMatchSizeLabel(matchSize)} (${voteCount}/${ballchasers.length})`,
      style: ButtonStyle.Primary,
    });
    const removeAllButton = new MessageButton({
      customId: ButtonCustomID.RemoveAll,
      label: "DEV: Remove All",
      style: ButtonStyle.Danger,
    });

    const voteMarker = this.lowerTierVoteMarker(matchSize);
    const ballChaserList = ballchasers
      .map((ballChaser) => {
        // + 1 since it seems that joining the queue calculates to 59 instead of 60
        const queueTime = ballChaser.queueTime?.diffNow().as("minutes") ?? 0;
        const voter = voterList.find((p) => p.id == ballChaser.id);
        const vote = players.get(ballChaser.id);
        if (voter && vote === matchSize && voteMarker) {
          return `${voteMarker} <@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        } else {
          return `<@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        }
      })
      .join("\n");

    embed
      .setTitle(`Voting For ${formatMatchSizeLabel(matchSize)} Has Started`)
      .setDescription(
        `All ${ballchasers.length} queued players must vote for ${formatMatchSizeLabel(matchSize)} ` +
          "in order to proceed with the match! \n\n" +
          ballChaserList
      );

    return {
      components: this.isDevEnvironment()
        ? [
            new ActionRowBuilder<ButtonBuilder>({
              components: [joinButton, leaveButton, voteMatchSizeButton, removeAllButton],
            }),
          ]
        : [new ActionRowBuilder<ButtonBuilder>({ components: [joinButton, leaveButton, voteMatchSizeButton] })],
      embeds: [embed],
    };
  }

  static voteCaptainsOrRandomMessage(
    ballchasers: ReadonlyArray<Readonly<PlayerInQueue>>,
    captainsVotes: number,
    randomVotes: number,
    voterList: PlayerInQueue[],
    players: Map<string, string>
  ): MessageOptions {
    const captainsCounterLabel = captainsVotes;
    const randomCounterLabel = randomVotes;
    const embed = new MessageEmbed({
      color: ColorCodes.Green,
      thumbnail: { url: this.normIconURL },
    });
    const randomTeamsButton = new MessageButton({
      customId: ButtonCustomID.CreateRandomTeam,
      label: "Random (" + randomCounterLabel.toString() + ")",
      style: ButtonStyle.Primary,
    });
    const pickCaptainsButton = new MessageButton({
      customId: ButtonCustomID.ChooseTeam,
      label: "Captains (" + captainsCounterLabel.toString() + ")",
      style: ButtonStyle.Primary,
    });
    const leaveButton = new MessageButton({
      customId: ButtonCustomID.LeaveQueue,
      label: "Leave",
      style: ButtonStyle.Danger,
    });
    const removeAllButton = new MessageButton({
      customId: ButtonCustomID.RemoveAll,
      label: "DEV: Remove All",
      style: ButtonStyle.Danger,
    });

    const cap = "\uD83C\uDDE8";
    const ran = "\uD83C\uDDF7";
    const ballChaserList = ballchasers
      .map((ballChaser) => {
        // + 1 since it seems that joining the queue calculates to 59 instead of 60
        const queueTime = ballChaser.queueTime?.diffNow().as("minutes") ?? 0;
        const voter = voterList.find((p) => p.id == ballChaser.id);
        const vote = players.get(ballChaser.id);
        if (voter && vote == ButtonCustomID.ChooseTeam) {
          return `${cap} <@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        } else if (voter && vote == ButtonCustomID.CreateRandomTeam) {
          return `${ran} <@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        } else {
          return `<@${ballChaser.id}> (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        }
      })
      .join("\n");

    embed
      .setTitle("Queue is Full")
      .setDescription("Vote for Captains or Random teams to get started! \n\n" + ballChaserList);

    return {
      components: this.isDevEnvironment()
        ? [
            new ActionRowBuilder<ButtonBuilder>({
              components: [pickCaptainsButton, randomTeamsButton, leaveButton, removeAllButton],
            }),
          ]
        : [new ActionRowBuilder<ButtonBuilder>({ components: [pickCaptainsButton, randomTeamsButton, leaveButton] })],
      embeds: [embed],
    };
  }

  static disabledVoteCaptainsOrRandomMessage(
    ballchasers: ReadonlyArray<Readonly<PlayerInQueue>>,
    captainsVotes: number,
    randomVotes: number,
    voterList: PlayerInQueue[],
    players: Map<string, string>
  ): MessageOptions {
    const captainsCounterLabel = captainsVotes;
    const randomCounterLabel = randomVotes;
    const embed = new MessageEmbed({
      color: ColorCodes.Green,
      thumbnail: { url: this.normIconURL },
    });
    const randomTeamsButton = new MessageButton({
      customId: ButtonCustomID.CreateRandomTeam,
      disabled: true,
      label: "Random (" + randomCounterLabel.toString() + ")",
      style: ButtonStyle.Primary,
    });
    const pickCaptainsButton = new MessageButton({
      customId: ButtonCustomID.ChooseTeam,
      disabled: true,
      label: "Captains (" + captainsCounterLabel.toString() + ")",
      style: ButtonStyle.Primary,
    });
    const leaveButton = new MessageButton({
      customId: ButtonCustomID.LeaveQueue,
      label: "Leave",
      style: ButtonStyle.Danger,
    });
    const removeAllButton = new MessageButton({
      customId: ButtonCustomID.RemoveAll,
      label: "DEV: Remove All",
      style: ButtonStyle.Danger,
    });

    const cap = "\uD83C\uDDE8";
    const ran = "\uD83C\uDDF7";
    const ballChaserList = ballchasers
      .map((ballChaser) => {
        // + 1 since it seems that joining the queue calculates to 59 instead of 60
        const queueTime = ballChaser.queueTime?.diffNow().as("minutes") ?? 0;
        const voter = voterList.find((p) => p.id == ballChaser.id);
        const vote = players.get(ballChaser.id);
        if (voter && vote == ButtonCustomID.ChooseTeam) {
          return `${cap} ${ballChaser.name} (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        } else if (voter && vote == ButtonCustomID.CreateRandomTeam) {
          return `${ran} ${ballChaser.name} (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        } else {
          return `${ballChaser.name} (${Math.min(queueTime + 1, 60).toFixed()} mins)`;
        }
      })
      .join("\n");

    embed
      .setTitle("Queue is Full")
      .setDescription("Vote for Captains or Random teams to get started! \n\n" + ballChaserList);

    return {
      components: this.isDevEnvironment()
        ? [
            new ActionRowBuilder<ButtonBuilder>({
              components: [pickCaptainsButton, randomTeamsButton, leaveButton, removeAllButton],
            }),
          ]
        : [new ActionRowBuilder<ButtonBuilder>({ components: [pickCaptainsButton, randomTeamsButton, leaveButton] })],
      embeds: [embed],
    };
  }

  private static winnerButtons(winner: Team | null) {
    const blue = new CustomButton({ customId: ButtonCustomID.ReportBlue });
    const orange = new CustomButton({ customId: ButtonCustomID.ReportOrange });
    if (winner === Team.Blue) blue.setStyle(ButtonStyle.Primary);
    if (winner === Team.Orange) orange.setStyle(ButtonStyle.Primary);
    return new ActionRowBuilder<ButtonBuilder>({ components: [blue, orange] });
  }

  static reportedTeamButtons(
    buttonInteraction: ButtonInteraction,
    activeMatchEmbed: MessageEmbed,
    companion = false
  ): MessageOptions {
    const winner = buttonInteraction.customId === ButtonCustomID.ReportBlue ? Team.Blue : Team.Orange;
    const reportedTeam = winner === Team.Blue ? "**Blue Team**" : "**Orange Team**";
    const newField: EmbedField = {
      inline: false,
      name: "Reporting",
      value:
        "<@" +
        buttonInteraction.user.id +
        "> reported " +
        reportedTeam +
        " as the winner.\nAwaiting confirmation from the other team...\n" +
        "If this is incorrect, click the button of the correct team.",
    };
    const embed = new MessageEmbed(activeMatchEmbed.data);
    if (embed.data.fields) {
      const updatedFields = embed.data.fields.map((field) => {
        if (field.name === "Reporting") {
          return newField;
        } else {
          return field;
        }
      });
      embed.setFields(updatedFields);
    }

    return {
      components: [ButtonBuilder.withCompanionLink(this.winnerButtons(winner), companion)],
      embeds: [embed],
    };
  }

  private static chunkEmbeds(embeds: MessageEmbed[]): MessageOptions[] {
    const payloads: MessageOptions[] = [];

    for (let index = 0; index < embeds.length; index += 10) {
      payloads.push({
        embeds: embeds.slice(index, index + 10),
      });
    }

    return payloads;
  }
}
