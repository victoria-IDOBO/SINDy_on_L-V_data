# ====================================================================================
# Functions for dealing with treatment schedules
# ====================================================================================
# Helper function to extract the treatment schedule from the data
from datetime import datetime
import numpy as np
import pandas as pd

def ConvertTDToTSFormat(timeVec, drugIntensityVec, mode="post", passaging=True):
    treatmentScheduleList = [] # Time intervals in which we have the same amount of drug
    tStart = timeVec[0]
    currDrugIntensity = drugIntensityVec[0]
    t_previous = timeVec[0]
    for i,t in enumerate(timeVec):
        if passaging: # Break schedule at every measurement as every measurement corresponds to a new passage
            if mode=="post":
                treatmentScheduleList.append([tStart,t,currDrugIntensity])
                tStart = t
                currDrugIntensity = drugIntensityVec[i]
            if mode=="pre":
                currDrugIntensity = drugIntensityVec[i]
                treatmentScheduleList.append([tStart,t,currDrugIntensity])
                tStart = t
        elif drugIntensityVec[i]!=currDrugIntensity and not (np.all(np.isnan([drugIntensityVec[i],currDrugIntensity]))): # Check if amount of drug has changed
            # Break schedule at every change in drug concentration
            if mode=="post":
                treatmentScheduleList.append([tStart,t,currDrugIntensity])
                tStart = t
            elif mode=="pre":
                treatmentScheduleList.append([tStart,t_previous,currDrugIntensity])
                tStart = t_previous
            currDrugIntensity = drugIntensityVec[i]
        t_previous = t
    treatmentScheduleList.append([tStart,timeVec[-1]+(tStart==timeVec[-1])*1,currDrugIntensity])
    return treatmentScheduleList

# Helper function to obtain treatment schedule from calibration data
def ExtractTreatmentFromDf(dataDf,timeColumn="Time",treatmentColumn="DrugConcentration", 
                           mode="post", passaging=False):
    timeVec = dataDf[timeColumn].values
    nDaysPreTreatment = int(timeVec.min())
    if nDaysPreTreatment != 0: # Add the pretreatment phase if it's not already added
        timeVec = np.concatenate((np.arange(0, nDaysPreTreatment), timeVec), axis=0)
    drugIntensityVec = dataDf[treatmentColumn].values
    drugIntensityVec = np.concatenate((np.zeros((nDaysPreTreatment,)), drugIntensityVec), axis=0)
    return ConvertTDToTSFormat(timeVec, drugIntensityVec, mode=mode, passaging=passaging)

# Turns a treatment schedule in list format (i.e. [tStart, tEnd, DrugConcentration]) into a time series
def TreatmentListToTS(treatmentList,tVec):
    drugConcentrationVec = np.zeros_like(tVec, dtype=float)
    for drugInterval in treatmentList:
        drugConcentrationVec[(tVec>=drugInterval[0]) & (tVec<=drugInterval[1])] = drugInterval[2]
    return drugConcentrationVec

# Extract the date as a datetime object from a model or experiment data frame
def GetDateFromDataFrame(df):
    year, month, day, hour, minute = [df[key].values[0] for key in ['Year','Month','Day','Hour','Minute']]
    hour = 12 if np.isnan(hour) else hour
    minute = 0 if np.isnan(minute) else minute
    return datetime.datetime(int(year),int(month),int(day),int(hour),int(minute))

# ------------------------------------ Plot drug bar ------------------------------------
def plot_drug_bar(drug_data_df, ax, timeColumn="Time", treatmentColumn="DrugConcentration", treatment_notation_mode="post",
                  plotDrugAsBar=True, drugBarPosition=0.85, barHeight=None, y2lim=None, alpha=1., drugBarColour="black", decorateY2=False, zorder=1, **kwargs):
    ax2 = ax.twinx()  # instantiate a second axes that shares the same x-axis
    if plotDrugAsBar:
        if type(drug_data_df) is pd.DataFrame:
            time_col = drug_data_df[timeColumn]
            treatment_list = ExtractTreatmentFromDf(drug_data_df, timeColumn=timeColumn,
                                                            treatmentColumn=treatmentColumn,
                                                            mode=treatment_notation_mode)
        elif type(drug_data_df) is list or type(drug_data_df) is np.ndarray:
            treatment_list = np.array(drug_data_df)
            time_col = np.arange(0, treatment_list[-1][1])
        else:
            raise ValueError("drug_data_df must be a pandas dataframe or a list")
        # Convert treatment list to time series
        drugConcentrationVec = TreatmentListToTS(treatmentList=treatment_list, tVec=time_col)
        # Normalise drug concentration to 0-1 (1=max dose(=initial dose))
        drugConcentrationVec[drugConcentrationVec < 0] = 0
        if np.max(drugConcentrationVec) != 0: # Only plot if there is actually a drug treatment
            if barHeight is None: 
                barHeight = 1 - drugBarPosition # Max height of the bar (above the drugBarPosition) relative to the y2 axis
            y2lim = (np.max(drugConcentrationVec) + 1e-12) if y2lim is None else y2lim
            drugConcentrationVec = np.array([x / y2lim for x in drugConcentrationVec])
            drugConcentrationVec = barHeight * drugConcentrationVec + drugBarPosition
            ax2.fill_between(time_col, drugBarPosition, drugConcentrationVec,
                                step="post", color=drugBarColour, alpha=alpha, label="Drug Concentration", zorder=zorder)
        ax2.axis("off")
    else:
        pass

    # Format y2 axis
    ax2.set_ylim([0, 1])
    ax2.tick_params(labelsize=28)
    if not decorateY2:
        ax2.set_yticklabels("")