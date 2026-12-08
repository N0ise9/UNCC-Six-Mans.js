import { ActionRowBuilder, ButtonBuilder, ButtonStyle } from "discord.js";
import CustomButton, { ButtonCustomID } from "./CustomButtons";

function isDevEnvironment(): boolean {
  return process.env["ENVIRONMENT"] === "dev";
}

const joinButton = new CustomButton({ customId: ButtonCustomID.JoinQueue });
const leaveButton = new CustomButton({ customId: ButtonCustomID.LeaveQueue });
const fillTeamButton = new CustomButton({ customId: ButtonCustomID.FillTeam });
const removeAllButton = new CustomButton({ customId: ButtonCustomID.RemoveAll });
const randomTeamsButton = new CustomButton({ customId: ButtonCustomID.CreateRandomTeam });
const chooseTeamsButton = new CustomButton({ customId: ButtonCustomID.ChooseTeam });
const breakMatchButton = new CustomButton({ customId: ButtonCustomID.BreakMatch });
const reportBlueWonButton = new CustomButton({ customId: ButtonCustomID.ReportBlue });
const reportOrangeWonButton = new CustomButton({ customId: ButtonCustomID.ReportOrange });
const brokenQueueButton = new CustomButton({ customId: ButtonCustomID.BrokenQueue });

export default class MessageButtons extends ButtonBuilder {
  static withCompanionLink(row: ActionRowBuilder<ButtonBuilder>, enabled: boolean): ActionRowBuilder<ButtonBuilder> {
    const url =
      enabled && process.env.NORM_COMPANION_DOWNLOAD_URL ? URL.parse(process.env.NORM_COMPANION_DOWNLOAD_URL) : null;
    if (url?.protocol === "https:" && !url.username && !url.password && url.href.length <= 512) {
      row.addComponents(
        new ButtonBuilder().setStyle(ButtonStyle.Link).setLabel("Open or download Norm Companion App").setURL(url.href)
      );
    }
    return row;
  }

  static queueButtons(): ActionRowBuilder<ButtonBuilder> {
    const components = [joinButton, leaveButton];
    if (isDevEnvironment()) {
      components.push(fillTeamButton, removeAllButton);
    }
    return new ActionRowBuilder({ components: components });
  }

  static fullQueueButtons(): ActionRowBuilder<ButtonBuilder> {
    const components = [chooseTeamsButton, randomTeamsButton, leaveButton];

    if (isDevEnvironment()) {
      components.push(removeAllButton);
    }
    return new ActionRowBuilder({ components: components });
  }

  static activeMatchButtons(): ActionRowBuilder<ButtonBuilder> {
    const components = [brokenQueueButton, reportBlueWonButton, reportOrangeWonButton];
    if (isDevEnvironment()) {
      components.push(breakMatchButton);
    }
    return new ActionRowBuilder({ components: components });
  }

  static breakMatchButtons(): ActionRowBuilder<ButtonBuilder> {
    return new ActionRowBuilder({ components: [breakMatchButton] });
  }

  static removeAllButtons(): ActionRowBuilder<ButtonBuilder> {
    return new ActionRowBuilder({ components: [removeAllButton] });
  }
}
