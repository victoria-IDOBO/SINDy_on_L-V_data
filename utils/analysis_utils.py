import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append("./")
import myUtils as utils

# ------------------------------------ Load data ------------------------------------
def load_patient_data(patient_id, data_dir="./data/"):
    """
    Load patient data from .txt file and assign proper column names as per 
    the directions provided by the authors in the 'readme.txt' in the data folder.
    The columns in the data are:
        Time: time in days since the first measurement
        PatientId: unique identifier for the patient
        Date: date of the measurement (YYYY-MM-DD h:mm:ss)
        PSA: prostate-specific antigen level (tumor burden marker; ng/mL)
        PSA_normalised: PSA level normalised to the first measurement
        Testosterone: testosterone level (ng/mL)
        Treatment_On: binary variable indicating whether the patient is on (1) or off (0) treatment
        CPA: Cyproterone acetate dose in mg
        LEU: Leuprolide acetate dose in mg (luteinizing hormone-releasing hormone agonist)
        CycleId: unique identifier for the treatment cycle; a cycle is defined as an on followed by an off period
        TimeOnStudy: time in days that the patient was on study for (and we have data)
        Progression: binary variable indicating whether the patient progressed on the study (1) or not (0)
        Metastatic: binary variable indicating whether the patient had metastatic disease (1) or not (0)
        Time_tanaka1: time in days as provided by Tanaka et al. (starting day is the first day of treatment)
        Time_tanaka2: second time measurement in days provided by Tanaka et al. ("The tenth column also shows the number of the day with another starting day.")

    Parameters:
    - patient_id: str, unique identifier for the patient
    - data_dir: str, directory where the data files are stored
    
    Returns:
    - df: pandas DataFrame containing the patient data
    """
    patients_with_relapse = [11, 12, 19, 25, 36, 41, 52, 54, 85, 88, 99, 101]
    patients_with_metastasis = [32, 46, 64, 83, 92]
    file_path = os.path.join(data_dir, f"patient%03d.txt" % patient_id)
    df = pd.read_csv(file_path, header=None)
    # Assign column names
    df.rename(columns={0: "PatientId", 1: "Date", 2: "CPA", 
                       3: "LEU", 4: "PSA", 5: "Testosterone", 
                       6: "CycleId", 7: "Treatment_On", 
                       8: "Time_tanaka1", 9: "Time_tanaka2"}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'], format="%Y/%m/%d %H:%M:%S")
    df['Time'] = (df['Date'] - df['Date'].min()).dt.days # days since first measurement
    df['PSA_normalised'] = df['PSA'] / df['PSA'].iloc[0] # normalise to first measurement
    df['TimeOnStudy'] = df['Time'].max() # time on study
    df['Progression'] = int(patient_id in patients_with_relapse) # whether the patient progressed on the study (1) or not (0)
    df['Metastatic'] = int(patient_id in patients_with_metastasis) # whether the patient had metastatic disease (1) or not (0)
    return df

# ------------------------------------ Plot data ------------------------------------
def plot_data(data_df, x="Time", y="PSA_normalised", as_scatter=True,
              style=None, hue=None, estimator=None,
              err_style="bars", errorbar=('ci', 95), color='black', linewidth=1.5, palette="tab10", legend=False,
              markerstyle='o', markersize=6, markeredgewidth=1., markeredgecolor='black', plot_kws={},
              plot_drug=True, treatment_column="Treatment_On", treatment_notation_mode="post",
              drug_bar_position=0.85, drug_colour="black", 
              xlim=None, ylim=None, y2lim=1,
              title="", label_axes=False,
              ax=None, figsize=(6, 4), **kwargs):
    '''
    Plot longitudinal data (e.g. cell counts), together with annotations of drug administration.
    :param data_df: Pandas data frame with longitudinal data to be plotted.
    :param x: Name (str) of the column with the time information.
    :param y: Name (str) of the column with the metric to be plotted on the y-axis (e.g. cell count, confluence, etc).
    :param style: Name (str) of the column with the style information (e.g. cell type).
    :param hue: Name (str) of the column with the hue information (e.g. drug treatment).
    :param estimator: Name (str) of the estimator to use for the line plot (e.g. mean, median).
    :param err_style: Name (str) of the error style to use for the line plot (e.g. bars, band).
    :param errorbar: Tuple with the type of error bar to plot and the confidence interval (e.g. ('ci', 95)).
    :param color: Colour of the line plot.
    :param linewidth: Width of the line plot.
    :param palette: Colour palette to use for the line plot.
    :param legend: Boolean; whether or not to show the legend.
    :param markerstyle: Style of the markers for the data points.
    :param markersize: Size of the markers for the data points.
    :param markeredgewidth: Width of the marker edge.
    :param markeredgecolor: Colour of the marker edge.
    :param lineplot_kws: Dictionary with additional keyword arguments for the line plot.
    :param plot_drug: Boolean; whether or not to plot the treatment schedule.
    :param treatment_column: Name (str) of the column with the information about the dose administered.
    :param treatment_notation_mode: Name (str) of the mode to use for the treatment notation (e.g. post, pre).
    :param drug_bar_position: Position of the drug bar when plotted across the top.
    :param drug_colour: Colour of the drug bar.
    :param xlim: x-axis limit.
    :param ylim: y-axis limit.
    :param y2lim: y2-axis limit.
    :param title: Title to put on the figure.
    :param label_axes: Boolean; whether or not to label the axes.
    :param ax: matplotlib axis to plot on. If none provided creates a new figure.
    :param figsize: Tuple, figure dimensions when creating new figure.
    :param kwargs: Other kwargs to pass to plotting functions.
    :return:
    '''
    if ax is None: fig, ax = plt.subplots(1, 1, figsize=figsize)
    # Set a number of defaults that I like
    plot_kws = {'style': style, 'hue': hue, 'color': color, 'legend': legend}
    # If hue is specified then use a palette
    if hue is not None:
        plot_kws['palette'] = palette
    
    # Plot the data
    if as_scatter:
        # Scatter plot
        plot_kws = {**plot_kws, # Add scatter plot specific keywords
                    **{'marker': markerstyle, 's': markersize**2, 
                       'edgecolor': markeredgecolor, 'linewidth': markeredgewidth}}
        sns.scatterplot(x=x, y=y, **plot_kws, ax=ax, data=data_df)
    else:
        # Line plot
        plot_kws = {**plot_kws, # Add line plot specific keywords
                    **{'linewidth': linewidth, 
                       'estimator': estimator, 'err_style': err_style, 'errorbar': errorbar,
                       'markerstyle': markerstyle, 'markersize': markersize, 
                       'markeredgewidth': markeredgewidth, 'markeredgecolor': markeredgecolor
                       }}
        # If no style is specified, use the "marker" keyword. Otherwise points won't show up.
        if plot_kws['style']==None: 
                plot_kws['marker'] = plot_kws['markerstyle']
        else:
            plot_kws['markers'] = plot_kws['markerstyle']
        plot_kws.pop('markerstyle')
        sns.lineplot(x=x, y=y, **plot_kws, ax=ax, data=data_df)

    # Plot the drug concentration
    if plot_drug:
        plot_drug_bar(data_df, ax, timeColumn=x, treatmentColumn=treatment_column, treatment_notation_mode=treatment_notation_mode, 
                      plotDrugAsBar=True, drugBarPosition=drug_bar_position, drugBarColour=drug_colour, y2lim=y2lim)

    # Format the plot
    if xlim is not None: ax.set_xlim(0, xlim)
    if ylim is None: 
        ylim = np.max(data_df[y]) * 1.3
    ax.set_ylim(0, ylim)

    # Decorate the plot
    if label_axes == False:
        ax.set_xlabel("")
        ax.set_ylabel("")
    ax.set_title(title)
    ax.tick_params(labelsize=kwargs.get("labelsize", 14))
    plt.tight_layout()

# ------------------------------------ Plot drug bar ------------------------------------
def plot_drug_bar(drug_data_df, ax, timeColumn="Time", treatmentColumn="DrugConcentration", treatment_notation_mode="post",
                  plotDrugAsBar=True, drugBarPosition=0.85, barHeight=None, y2lim=None, alpha=1., drugBarColour="black", decorateY2=False, zorder=1, **kwargs):
    ax2 = ax.twinx()  # instantiate a second axes that shares the same x-axis
    if plotDrugAsBar:
        if type(drug_data_df) is pd.DataFrame:
            time_col = drug_data_df[timeColumn]
            treatment_list = utils.ExtractTreatmentFromDf(drug_data_df, timeColumn=timeColumn,
                                                            treatmentColumn=treatmentColumn,
                                                            mode=treatment_notation_mode)
        elif type(drug_data_df) is list or type(drug_data_df) is np.ndarray:
            treatment_list = np.array(drug_data_df)
            time_col = np.arange(0, treatment_list[-1][1])
        else:
            raise ValueError("drug_data_df must be a pandas dataframe or a list")
        # Convert treatment list to time series
        drugConcentrationVec = utils.TreatmentListToTS(treatmentList=treatment_list, tVec=time_col)
        # Normalise drug concentration to 0-1 (1=max dose(=initial dose))
        drugConcentrationVec[drugConcentrationVec < 0] = 0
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
