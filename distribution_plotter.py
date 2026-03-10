import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


def plot_missing_vs_frequent(data, column, target, frequent_value):
    """
    Plot the distribution of the target variable for houses that show 
    the most frequent category versus those with missing data.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        The dataset containing the column and target
    column : str
        The name of the categorical column to analyze
    target : str
        The name of the target variable (e.g., 'SalePrice')
    frequent_value : str
        The most frequent category value to compare against missing data
    
    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    """
    fig = plt.figure()
    ax = fig.add_subplot(111)
    
    # select and plot houses with the most frequent label
    data[data[column] == frequent_value][target].plot(kind="kde", ax=ax)
    
    # select and plot houses with missing data in the variable
    data[data[column].isnull()][target].plot(kind="kde", ax=ax, color="red")
    
    # add the legend
    lines, labels = ax.get_legend_handles_labels()
    labels = [f"Houses with {frequent_value}", "Houses with NA"]
    ax.legend(lines, labels, loc="best")
    
    # add figure title
    plt.title(column)
    
    return fig, ax


def plot_original_vs_imputed(original_data, imputed_data, column, target, category_value):
    """
    Plot the distribution of the target variable before and after imputation
    for a specific category.
    
    Parameters:
    -----------
    original_data : pandas.Series
        The original distribution of the target variable (before imputation)
    imputed_data : pandas.DataFrame
        The dataset after imputation
    column : str
        The name of the categorical column that was imputed
    target : str
        The name of the target variable (e.g., 'SalePrice')
    category_value : str
        The category value to compare (e.g., the most frequent category)
    
    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    """
    fig = plt.figure()
    ax = fig.add_subplot(111)
    
    # original distribution of the target for the category
    original_data.plot(kind="kde", ax=ax)
    
    # distribution of the variable after imputation
    imputed_data[imputed_data[column] == category_value][target].plot(kind="kde", ax=ax, color="red")
    
    # add the legend
    lines, labels = ax.get_legend_handles_labels()
    labels = ["Original variable", "Imputed variable"]
    ax.legend(lines, labels, loc="best")
    
    # add title
    plt.title(column)
    
    return fig, ax


def plot_mode_imputation_impact(df, X_train, X_test, cat_col, mode_val=None):
    """
    Plot stacked bar charts showing the impact of mode imputation on train and test sets.
    Shows original values vs values added by imputation.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The original dataset before train/test split (with missing values)
    X_train : pandas.DataFrame
        The training set after imputation
    X_test : pandas.DataFrame
        The test set after imputation
    cat_col : str
        The name of the categorical column that was imputed
    mode_val : str, optional
        The mode value used for imputation. If None, will be derived from X_train
    
    Returns:
    --------
    fig : matplotlib figure object
    
    Usage:
    ------
    # Before imputation, pass original df and get mode
    mode_val = X_train[cat_col].mode()[0]
    
    # Apply imputation
    X_train[cat_col] = X_train[cat_col].fillna(mode_val)
    X_test[cat_col] = X_test[cat_col].fillna(mode_val)
    
    # Then plot
    plot_mode_imputation_impact(df, X_train, X_test, cat_col, mode_val)
    """
    if mode_val is None:
        mode_val = X_train[cat_col].mode()[0]
    
    # Always derive original missing mask from raw df — safe to re-run
    train_missing_mask = df.loc[X_train.index, cat_col].isna()
    test_missing_mask = df.loc[X_test.index, cat_col].isna()
    
    # Get sorted categories
    cats = sorted(X_train[cat_col].unique())
    
    def build_stacked(series, missing_mask, cats, mode):
        known = series[~missing_mask].value_counts().reindex(cats, fill_value=0)
        added = pd.Series({c: int(missing_mask.sum()) if c == mode else 0 for c in cats})
        return known, added
    
    train_known, train_added = build_stacked(X_train[cat_col], train_missing_mask, cats, mode_val)
    test_known, test_added = build_stacked(X_test[cat_col], test_missing_mask, cats, mode_val)
    
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    
    for idx, (ax, known, added, split) in enumerate([
        (axes[0], train_known, train_added, 'Train'),
        (axes[1], test_known, test_added, 'Test'),
    ]):
        x = np.arange(len(cats))
        b1 = ax.bar(x, known.values, color='#4C9BE8', edgecolor='white', width=0.45, label='Original')
        b2 = ax.bar(x, added.values, bottom=known.values, color='#E8884C', edgecolor='white', width=0.45, label='Added by imputation')
        
        max_y = int((known + added).max())
        ax.set_yticks(range(0, max_y + 50, 50))
        ax.set_title(split, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=10)
        ax.set_ylabel('Count', fontsize=9)
        ax.set_xlabel(cat_col, fontsize=9)
    
    # Single shared legend below the plots
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.08), frameon=True)
    
    plt.suptitle(f'Mode Imputation on {cat_col}  (mode = "{mode_val}")', fontsize=12)
    plt.tight_layout()
    
    # Print summary
    print(f"Train — original missing: {train_missing_mask.sum()}  |  after: {X_train[cat_col].isna().sum()}")
    print(f"Test  — original missing: {test_missing_mask.sum()}   |  after: {X_test[cat_col].isna().sum()}")
    
    return fig


def plot_categories_distribution(df, variable, target):
    """
    Plot the distribution of the target variable for each category in a categorical variable.
    Creates overlapping KDE plots for all categories.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset containing the variable and target
    variable : str
        The name of the categorical variable to analyze
    target : str
        The name of the target variable (e.g., 'SalePrice')
    
    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    
    Usage:
    ------
    plot_categories_distribution(X_train, "FireplaceQu", "SalePrice")
    plt.show()
    """
    fig = plt.figure()
    ax = fig.add_subplot(111)
    
    for category in df[variable].unique():
        df[df[variable] == category][target].plot(kind="kde", ax=ax)
    
    # add the legend
    lines, labels = ax.get_legend_handles_labels()
    labels = df[variable].unique()
    ax.legend(lines, labels, loc="best")
    
    return fig, ax


def plot_knn_mice_imputation(X_train, col, n_neighbors=5, max_iter=10, random_state=42):
    """
    Perform KNN and MICE imputation on a numerical column and visualize the results
    with 4 subplots showing before/after comparisons for both methods.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        The training dataset with missing values
    col : str
        The name of the numerical column to impute
    n_neighbors : int, default=5
        Number of neighbors for KNN imputation
    max_iter : int, default=10
        Maximum number of iterations for MICE
    random_state : int, default=42
        Random state for MICE imputation
    
    Returns:
    --------
    fig : matplotlib figure object
    results : dict
        Dictionary containing:
        - 'knn_imputed': DataFrame with KNN imputed values
        - 'mice_imputed': DataFrame with MICE imputed values
    
    Usage:
    ------
    fig, results = plot_knn_mice_imputation(X_train, 'school_rating', n_neighbors=5)
    plt.show()
    """
    # Store before data
    before_data = X_train[col].copy()
    
    # Get numeric columns for imputation
    num_cols_train = X_train.select_dtypes(include='number').columns.tolist()
    
    # KNN Imputation
    knn_imputer = KNNImputer(n_neighbors=n_neighbors)
    X_train_knn_imputed = pd.DataFrame(
        knn_imputer.fit_transform(X_train[num_cols_train]),
        columns=num_cols_train,
        index=X_train.index
    )
    after_knn = X_train_knn_imputed[col]
    
    # MICE Imputation
    mice_imputer = IterativeImputer(random_state=random_state, max_iter=max_iter)
    X_train_mice_imputed = pd.DataFrame(
        mice_imputer.fit_transform(X_train[num_cols_train]),
        columns=num_cols_train,
        index=X_train.index
    )
    after_mice = X_train_mice_imputed[col]
    
    # Create 2x2 subplot figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ===== KNN ROW =====
    # KNN Boxplot
    box_data_knn = [before_data.dropna(), after_knn]
    bp_knn = axes[0, 0].boxplot(box_data_knn, labels=['Before\n(NaN dropped)', 'After\n(KNN imputed)'],
                                 patch_artist=True, widths=0.5,
                                 medianprops=dict(color='black', linewidth=2))
    bp_knn['boxes'][0].set_facecolor('steelblue')
    bp_knn['boxes'][1].set_facecolor('mediumpurple')
    axes[0, 0].set_title(f'KNN — Boxplot Before vs After (k={n_neighbors})', fontsize=11)
    axes[0, 0].set_ylabel(col)
    
    # KNN KDE
    sns.kdeplot(before_data.dropna(), ax=axes[0, 1], color='steelblue', linewidth=2, label='Before (known values)')
    sns.kdeplot(after_knn, ax=axes[0, 1], color='mediumpurple', linewidth=2, linestyle='--', label='After (KNN imputed)')
    axes[0, 1].set_title(f'KNN — Distribution Before vs After (k={n_neighbors})', fontsize=11)
    axes[0, 1].set_xlabel(col)
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].legend()
    
    # ===== MICE ROW =====
    # MICE Boxplot
    box_data_mice = [before_data.dropna(), after_mice]
    bp_mice = axes[1, 0].boxplot(box_data_mice, labels=['Before\n(NaN dropped)', 'After\n(MICE imputed)'],
                                  patch_artist=True, widths=0.5,
                                  medianprops=dict(color='black', linewidth=2))
    bp_mice['boxes'][0].set_facecolor('steelblue')
    bp_mice['boxes'][1].set_facecolor('coral')
    axes[1, 0].set_title(f'MICE — Boxplot Before vs After (max_iter={max_iter})', fontsize=11)
    axes[1, 0].set_ylabel(col)
    
    # MICE KDE
    sns.kdeplot(before_data.dropna(), ax=axes[1, 1], color='steelblue', linewidth=2, label='Before (known values)')
    sns.kdeplot(after_mice, ax=axes[1, 1], color='coral', linewidth=2, linestyle='--', label='After (MICE imputed)')
    axes[1, 1].set_title(f'MICE — Distribution Before vs After (max_iter={max_iter})', fontsize=11)
    axes[1, 1].set_xlabel(col)
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].legend()
    
    plt.suptitle(f'KNN vs MICE Imputation Comparison for {col}', fontsize=13, y=0.995)
    plt.tight_layout()
    
    # Print summary statistics
    n_missing = before_data.isna().sum()
    n_total = len(before_data)
    
    print(f"\n{'='*60}")
    print(f"Imputation Summary for '{col}'")
    print(f"{'='*60}")
    print(f"Total observations: {n_total}")
    print(f"Missing values: {n_missing} ({n_missing/n_total*100:.1f}%)")
    print(f"Non-missing values: {n_total - n_missing}")
    print(f"\nKNN Imputation (k={n_neighbors}):")
    print(f"  - Values imputed: {n_missing}")
    print(f"  - Mean before: {before_data.dropna().mean():.3f}")
    print(f"  - Mean after: {after_knn.mean():.3f}")
    print(f"\nMICE Imputation (max_iter={max_iter}):")
    print(f"  - Values imputed: {n_missing}")
    print(f"  - Mean before: {before_data.dropna().mean():.3f}")
    print(f"  - Mean after: {after_mice.mean():.3f}")
    print(f"{'='*60}\n")
    
    results = {
        'knn_imputed': X_train_knn_imputed,
        'mice_imputed': X_train_mice_imputed
    }
    
    return fig, results


def plot_mean_knn_mice_comparison(X_train, col, n_neighbors=5, max_iter=10, random_state=42):
    """
    Compare Mean, KNN, and MICE imputation methods with 3x2 grid of visualizations.
    Shows KDE and boxplot for each method.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        The training dataset with missing values
    col : str
        The name of the numerical column to impute and compare
    n_neighbors : int, default=5
        Number of neighbors for KNN imputation
    max_iter : int, default=10
        Maximum number of iterations for MICE
    random_state : int, default=42
        Random state for MICE imputation
    
    Returns:
    --------
    fig : matplotlib figure object
    results : dict
        Dictionary containing:
        - 'mean_imputed': DataFrame with Mean imputed values
        - 'knn_imputed': DataFrame with KNN imputed values
        - 'mice_imputed': DataFrame with MICE imputed values
    
    Usage:
    ------
    fig, results = plot_mean_knn_mice_comparison(X_train, 'company_tenure', n_neighbors=5, max_iter=10)
    plt.show()
    """
    from sklearn.impute import SimpleImputer
    
    # Store before data
    before_data = X_train[col].copy()
    
    # Get numeric columns for imputation
    num_cols_train = X_train.select_dtypes(include='number').columns.tolist()
    
    # Mean Imputation
    mean_imputer = SimpleImputer(strategy='mean')
    X_train_mean_imputed = pd.DataFrame(
        mean_imputer.fit_transform(X_train[num_cols_train]),
        columns=num_cols_train,
        index=X_train.index
    )
    after_mean = X_train_mean_imputed[col]
    
    # KNN Imputation
    knn_imputer = KNNImputer(n_neighbors=n_neighbors)
    X_train_knn_imputed = pd.DataFrame(
        knn_imputer.fit_transform(X_train[num_cols_train]),
        columns=num_cols_train,
        index=X_train.index
    )
    after_knn = X_train_knn_imputed[col]
    
    # MICE Imputation
    mice_imputer = IterativeImputer(random_state=random_state, max_iter=max_iter)
    X_train_mice_imputed = pd.DataFrame(
        mice_imputer.fit_transform(X_train[num_cols_train]),
        columns=num_cols_train,
        index=X_train.index
    )
    after_mice = X_train_mice_imputed[col]
    
    # Create 3x2 subplot figure
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    
    # ===== MEAN ROW =====
    # Mean Overlapping KDE
    sns.kdeplot(before_data.dropna(), ax=axes[0, 0], color='steelblue', linewidth=2, label='Before')
    sns.kdeplot(after_mean, ax=axes[0, 0], color='teal', linewidth=2, label='After (Mean)')
    axes[0, 0].set_title('Mean - Overlapping KDE', fontsize=12)
    axes[0, 0].set_xlabel(col)
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Mean Boxplot
    box_data_mean = pd.DataFrame({
        'Before': before_data.dropna(),
        'After (Mean)': after_mean
    }).melt(var_name='Status', value_name=col)
    sns.boxplot(data=box_data_mean, x='Status', y=col, ax=axes[0, 1], 
                palette=['steelblue', 'teal'])
    axes[0, 1].set_title('Mean - Boxplot Comparison', fontsize=12)
    axes[0, 1].set_xlabel('')
    
    # ===== KNN ROW =====
    # KNN Overlapping KDE
    sns.kdeplot(before_data.dropna(), ax=axes[1, 0], color='steelblue', linewidth=2, label='Before')
    sns.kdeplot(after_knn, ax=axes[1, 0], color='mediumpurple', linewidth=2, label='After (KNN)')
    axes[1, 0].set_title(f'KNN - Overlapping KDE (k={n_neighbors})', fontsize=12)
    axes[1, 0].set_xlabel(col)
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # KNN Boxplot
    box_data_knn = pd.DataFrame({
        'Before': before_data.dropna(),
        'After (KNN)': after_knn
    }).melt(var_name='Status', value_name=col)
    sns.boxplot(data=box_data_knn, x='Status', y=col, ax=axes[1, 1], 
                palette=['steelblue', 'mediumpurple'])
    axes[1, 1].set_title(f'KNN - Boxplot Comparison (k={n_neighbors})', fontsize=12)
    axes[1, 1].set_xlabel('')
    
    # ===== MICE ROW =====
    # MICE Overlapping KDE
    sns.kdeplot(before_data.dropna(), ax=axes[2, 0], color='steelblue', linewidth=2, label='Before')
    sns.kdeplot(after_mice, ax=axes[2, 0], color='coral', linewidth=2, label='After (MICE)')
    axes[2, 0].set_title(f'MICE - Overlapping KDE (max_iter={max_iter})', fontsize=12)
    axes[2, 0].set_xlabel(col)
    axes[2, 0].set_ylabel('Density')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    # MICE Boxplot
    box_data_mice = pd.DataFrame({
        'Before': before_data.dropna(),
        'After (MICE)': after_mice
    }).melt(var_name='Status', value_name=col)
    sns.boxplot(data=box_data_mice, x='Status', y=col, ax=axes[2, 1], 
                palette=['steelblue', 'coral'])
    axes[2, 1].set_title(f'MICE - Boxplot Comparison (max_iter={max_iter})', fontsize=12)
    axes[2, 1].set_xlabel('')
    
    # Overall title
    n_missing = before_data.isna().sum()
    plt.suptitle(f'{col} Imputation Comparison: Mean vs KNN vs MICE (Train: {n_missing} missing)', 
                 fontsize=13, y=0.995)
    plt.tight_layout()
    
    # Print summary statistics
    n_total = len(before_data)
    
    print(f"\n{'='*70}")
    print(f"Imputation Comparison for '{col}'")
    print(f"{'='*70}")
    print(f"Total observations: {n_total}")
    print(f"Missing values: {n_missing} ({n_missing/n_total*100:.1f}%)")
    print(f"Non-missing values: {n_total - n_missing}")
    print(f"\nMean Imputation:")
    print(f"  - Mean before: {before_data.dropna().mean():.3f}")
    print(f"  - Mean after: {after_mean.mean():.3f}")
    print(f"\nKNN Imputation (k={n_neighbors}):")
    print(f"  - Mean after: {after_knn.mean():.3f}")
    print(f"\nMICE Imputation (max_iter={max_iter}):")
    print(f"  - Mean after: {after_mice.mean():.3f}")
    print(f"\nComparison: Mean: {after_mean.mean():.2f} | KNN: {after_knn.mean():.2f} | MICE: {after_mice.mean():.2f}")
    print(f"{'='*70}\n")
    
    results = {
        'mean_imputed': X_train_mean_imputed,
        'knn_imputed': X_train_knn_imputed,
        'mice_imputed': X_train_mice_imputed
    }
    
    return fig, results


def plot_train_test_imputation(X_train, X_test, col, num_cols, imputer_name='KNN', n_neighbors=5, random_state=42, max_iter=10):
    """
    Perform KNN or MICE imputation on train and test sets and visualize the results
    with a 2x2 grid showing train vs test comparisons.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        The training dataset with missing values
    X_test : pandas.DataFrame
        The test dataset with missing values
    col : str
        The name of the numerical column to visualize
    num_cols : list
        List of numerical column names to use for imputation
    imputer_name : str, default='KNN'
        Type of imputer to use: 'KNN' or 'MICE'
    n_neighbors : int, default=5
        Number of neighbors for KNN imputation (only used if imputer_name='KNN')
    random_state : int, default=42
        Random state for MICE imputation (only used if imputer_name='MICE')
    max_iter : int, default=10
        Maximum iterations for MICE (only used if imputer_name='MICE')
    
    Returns:
    --------
    fig : matplotlib figure object
    results : dict
        Dictionary containing:
        - 'X_train_imputed': DataFrame with imputed train values
        - 'X_test_imputed': DataFrame with imputed test values
    
    Usage:
    ------
    num_cols_X = X_train.select_dtypes(include='number').columns.tolist()
    fig, results = plot_train_test_imputation(X_train, X_test, 'Resting_BPM', num_cols_X, 'KNN', n_neighbors=5)
    plt.show()
    
    # Or for MICE:
    fig, results = plot_train_test_imputation(X_train, X_test, 'Resting_BPM', num_cols_X, 'MICE', max_iter=10)
    plt.show()
    """
    # Capture before series
    train_before = X_train[col].copy()
    test_before = X_test[col].copy()
    
    # Prepare data
    X_train_copy = X_train[num_cols].copy()
    X_test_copy = X_test[num_cols].copy()
    
    # Select and fit imputer
    if imputer_name.upper() == 'KNN':
        imputer = KNNImputer(n_neighbors=n_neighbors)
        param_str = f'k={n_neighbors}'
    elif imputer_name.upper() == 'MICE':
        imputer = IterativeImputer(random_state=random_state, max_iter=max_iter)
        param_str = f'max_iter={max_iter}'
    else:
        raise ValueError("imputer_name must be 'KNN' or 'MICE'")
    
    # Fit on train, transform both
    X_train_arr = imputer.fit_transform(X_train_copy)
    X_test_arr = imputer.transform(X_test_copy)
    
    # Convert back to DataFrames
    X_train_imputed = pd.DataFrame(X_train_arr, columns=num_cols, index=X_train.index)
    X_test_imputed = pd.DataFrame(X_test_arr, columns=num_cols, index=X_test.index)
    
    # Get after series
    train_after = X_train_imputed[col]
    test_after = X_test_imputed[col]
    
    # Create 2x2 grid: top row = KDE, bottom row = Boxplot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Train KDE
    sns.kdeplot(train_before.dropna(), ax=axes[0, 0], color='steelblue', linewidth=2, label='Before')
    sns.kdeplot(train_after, ax=axes[0, 0], color='mediumpurple', linewidth=2, linestyle='--', label=f'After {imputer_name}')
    axes[0, 0].set_title(f'Train — {col} Distribution', fontsize=12)
    axes[0, 0].set_xlabel(col)
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].legend()
    
    # Test KDE
    sns.kdeplot(test_before.dropna(), ax=axes[0, 1], color='steelblue', linewidth=2, label='Before')
    sns.kdeplot(test_after, ax=axes[0, 1], color='tomato', linewidth=2, linestyle='--', label=f'After {imputer_name}')
    axes[0, 1].set_title(f'Test — {col} Distribution', fontsize=12)
    axes[0, 1].set_xlabel(col)
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].legend()
    
    # Train Boxplot
    bp1 = axes[1, 0].boxplot([train_before.dropna(), train_after],
                              labels=['Before\n(NaN dropped)', f'After\n({imputer_name})'],
                              patch_artist=True, widths=0.5,
                              medianprops=dict(color='black', linewidth=2))
    bp1['boxes'][0].set_facecolor('steelblue')
    bp1['boxes'][1].set_facecolor('mediumpurple')
    axes[1, 0].set_title(f'Train — {col} Boxplot', fontsize=12)
    axes[1, 0].set_ylabel(col)
    
    # Test Boxplot
    bp2 = axes[1, 1].boxplot([test_before.dropna(), test_after],
                              labels=['Before\n(NaN dropped)', f'After\n({imputer_name})'],
                              patch_artist=True, widths=0.5,
                              medianprops=dict(color='black', linewidth=2))
    bp2['boxes'][0].set_facecolor('steelblue')
    bp2['boxes'][1].set_facecolor('tomato')
    axes[1, 1].set_title(f'Test — {col} Boxplot', fontsize=12)
    axes[1, 1].set_ylabel(col)
    
    plt.suptitle(f'{imputer_name} Imputation on {col} — Train vs Test ({param_str})', fontsize=13, y=1.01)
    plt.tight_layout()
    
    # Print summary
    train_missing_before = train_before.isna().sum()
    test_missing_before = test_before.isna().sum()
    train_missing_after = train_after.isna().sum()
    test_missing_after = test_after.isna().sum()
    
    print(f"\n{'='*60}")
    print(f"{imputer_name} Imputation Summary for '{col}'")
    print(f"{'='*60}")
    print(f"Train — Missing before: {train_missing_before}  |  After: {train_missing_after}")
    print(f"Test  — Missing before: {test_missing_before}   |  After: {test_missing_after}")
    print(f"\nTrain — Mean before: {train_before.dropna().mean():.3f}  |  After: {train_after.mean():.3f}")
    print(f"Test  — Mean before: {test_before.dropna().mean():.3f}   |  After: {test_after.mean():.3f}")
    print(f"{'='*60}\n")
    
    results = {
        'X_train_imputed': X_train_imputed,
        'X_test_imputed': X_test_imputed
    }
    
    return fig, results


def plot_rare_label_analysis(X_train, X_test, col, threshold_pct=5.0, figsize=(14, 5), fill_na='Missing', stage='Pre-grouping'):
    """
    Plot side-by-side distribution of a categorical variable for train and test sets
    with threshold line to identify rare labels. Can be used both before and after grouping.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        The training dataset
    X_test : pandas.DataFrame
        The test dataset
    col : str
        The name of the categorical column to analyze
    threshold_pct : float, default=5.0
        Percentage threshold below which labels are considered rare
    figsize : tuple, default=(14, 5)
        Figure size (width, height)
    fill_na : str or None, default='Missing'
        Value to use for filling NaN values. If None, NaN values are not filled.
    stage : str, default='Pre-grouping'
        Stage label for the title (e.g., 'Pre-grouping' or 'Post-grouping')
    
    Returns:
    --------
    fig : matplotlib figure object
    stats : dict
        Dictionary containing:
        - 'train_pct': Series with train percentages
        - 'test_pct': Series with test percentages
        - 'train_rare': Series with train rare labels (below threshold)
        - 'test_rare': Series with test rare labels (below threshold)
    
    Usage:
    ------
    # Before grouping - identify rare labels
    fig, stats = plot_rare_label_analysis(X_train, X_test, 'Gym Location', threshold_pct=5.0, stage='Pre-grouping')
    plt.show()
    
    # After grouping - verify it worked
    fig, stats = plot_rare_label_analysis(X_train, X_test, 'Gym Location', threshold_pct=5.0, stage='Post-grouping', fill_na=None)
    plt.show()
    """
    if col not in X_train.columns or col not in X_test.columns:
        print(f"'{col}' not found in X_train/X_test.")
        return None, None
    
    # Calculate percentage distributions
    if fill_na is not None:
        train_pct = (
            X_train[col]
            .fillna(fill_na)
            .value_counts(normalize=True)
            .mul(100)
            .sort_values(ascending=False)
        )
        test_pct = (
            X_test[col]
            .fillna(fill_na)
            .value_counts(normalize=True)
            .mul(100)
            .sort_values(ascending=False)
        )
    else:
        train_pct = (
            X_train[col]
            .value_counts(normalize=True)
            .mul(100)
            .sort_values(ascending=False)
        )
        test_pct = (
            X_test[col]
            .value_counts(normalize=True)
            .mul(100)
            .sort_values(ascending=False)
        )
    
    # Create side-by-side plots
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    
    for ax, pct_series, split in [
        (axes[0], train_pct, 'Train'),
        (axes[1], test_pct, 'Test'),
    ]:
        sns.barplot(x=pct_series.index, y=pct_series.values, color='steelblue', edgecolor='black', ax=ax)
        ax.axhline(threshold_pct, color='tomato', linestyle='--', linewidth=2, label=f'{threshold_pct:.0f}% threshold')
        
        # Add percentage labels on bars
        for i, v in enumerate(pct_series.values):
            ax.text(i, v + 0.25, f'{v:.1f}%', ha='center', va='bottom', fontsize=9)
        
        ax.set_title(f'{split} — {col} Distribution', fontsize=12)
        ax.set_xlabel(col)
        ax.set_ylabel('Percentage (%)')
        ax.tick_params(axis='x', rotation=35)
        for label in ax.get_xticklabels():
            label.set_ha('right')
        ax.legend()
    
    plt.suptitle(f'{stage}: {col} with {threshold_pct:.0f}% Rare-Label Threshold', fontsize=13)
    plt.tight_layout()
    
    # Identify rare labels
    train_rare = train_pct[train_pct < threshold_pct]
    test_rare = test_pct[test_pct < threshold_pct]
    
    print(f"\n{'='*60}")
    print(f"{stage} - Rare Label Analysis for '{col}'")
    print(f"{'='*60}")
    print(f"Train — Total categories: {len(train_pct)}  |  Rare (< {threshold_pct:.0f}%): {len(train_rare)}")
    print(f"Test  — Total categories: {len(test_pct)}   |  Rare (< {threshold_pct:.0f}%): {len(test_rare)}")
    
    if not train_rare.empty:
        print(f"\nTrain rare labels (< {threshold_pct:.0f}%):")
        for label, pct in train_rare.items():
            print(f"  {label}: {pct:.2f}%")
    else:
        print(f"\n✓ Train: No categories below {threshold_pct:.0f}% threshold")
    
    if not test_rare.empty:
        print(f"\nTest rare labels (< {threshold_pct:.0f}%):")
        for label, pct in test_rare.items():
            print(f"  {label}: {pct:.2f}%")
    else:
        print(f"✓ Test: No categories below {threshold_pct:.0f}% threshold")
    
    if train_rare.empty and test_rare.empty:
        print(f"\n✓✓ Success: No rare labels in either train or test set!")
    
    print(f"{'='*60}\n")
    
    stats = {
        'train_pct': train_pct,
        'test_pct': test_pct,
        'train_rare': train_rare,
        'test_rare': test_rare
    }
    
    return fig, stats


def plot_imputation_comparison(before_data, after_data, col_name):
    """
    Visualize before vs after imputation with overlapping KDE and side-by-side boxplots.
    
    Parameters:
    -----------
    before_data : pandas.Series
        The data before imputation (with missing values)
    after_data : pandas.Series
        The data after imputation (no missing values)
    col_name : str
        Name of the column being imputed
    
    Returns:
    --------
    fig : matplotlib figure object
    
    Usage:
    ------
    # Save before state
    salary_before = X_train['salary'].copy()
    
    # Apply imputation
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='mean')
    X_train[['salary']] = imputer.fit_transform(X_train[['salary']])
    
    # Visualize
    fig = plot_imputation_comparison(salary_before, X_train['salary'], 'salary')
    plt.show()
    """
    # Calculate statistics
    missing_count = before_data.isnull().sum()
    mean_before = before_data.dropna().mean()
    mean_after = after_data.mean()
    
    # Create 1x2 subplot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Overlapping KDE plots
    sns.kdeplot(before_data.dropna(), ax=axes[0], color='steelblue', linewidth=2, label='Before')
    sns.kdeplot(after_data, ax=axes[0], color='teal', linewidth=2, label='After')
    axes[0].set_title(f'{col_name} Distribution - Overlapping KDE (Train)', fontsize=12)
    axes[0].set_xlabel(col_name)
    axes[0].set_ylabel('Density')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Right: Boxplots side by side
    box_data = pd.DataFrame({
        'Before': before_data.dropna(),
        'After': after_data
    })
    box_data_melted = box_data.melt(var_name='Status', value_name=col_name)
    sns.boxplot(data=box_data_melted, x='Status', y=col_name, ax=axes[1], 
                palette=['steelblue', 'teal'])
    axes[1].set_title(f'{col_name} Distribution - Boxplot Comparison (Train)', fontsize=12)
    axes[1].set_xlabel('')
    axes[1].set_ylabel(col_name)
    
    plt.tight_layout()
    
    # Print summary
    print(f"Missing values: {missing_count}")
    print(f"Mean before: {mean_before:.2f} | Mean after: {mean_after:.2f}")
    
    return fig


def plot_encoding_workflow(X_train, X_test, y_train, y_test, cat_col, encoding_dict, 
                           encoding_name='Mean', figsize=(16, 5)):
    """
    Visualize the complete encoding workflow: original distribution, encoded train, 
    and encoded test to verify monotonic relationship preservation.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        Training dataset with original categorical variable
    X_test : pandas.DataFrame
        Test dataset with original categorical variable
    y_train : pandas.Series
        Training target variable
    y_test : pandas.Series
        Test target variable
    cat_col : str
        Name of the categorical column to encode
    encoding_dict : dict
        Dictionary mapping categories to encoded values (e.g., from mean encoding)
    encoding_name : str, default='Mean'
        Name of encoding method (e.g., 'Mean', 'Ordered Ordinal', 'WoE')
    figsize : tuple, default=(16, 5)
        Figure size (width, height)
    
    Returns:
    --------
    fig : matplotlib figure object
    results : dict
        Dictionary containing:
        - 'encoded_train': Series with encoded train values
        - 'encoded_test': Series with encoded test values
        - 'train_correlation': Correlation between encoded values and target
        - 'test_correlation': Correlation between encoded values and target
        - 'monotonic_train': Boolean indicating if train relationship is monotonic
        - 'monotonic_test': Boolean indicating if test relationship is monotonic
    
    Usage:
    ------
    # Example with mean encoding
    cat_col = 'Neighborhood'
    mean_encoding = X_train.groupby(cat_col)[y_train.name].mean().to_dict()
    
    fig, results = plot_encoding_workflow(X_train, X_test, y_train, y_test, 
                                          cat_col, mean_encoding, 
                                          encoding_name='Mean')
    plt.show()
    """
    # Apply encoding to train and test
    encoded_train = X_train[cat_col].map(encoding_dict)
    encoded_test = X_test[cat_col].map(encoding_dict)
    
    # Calculate correlations
    train_corr = encoded_train.corr(y_train)
    test_corr = encoded_test.corr(y_test)
    
    # === PLOT 1: Relationship between category and target ===
    fig = plt.figure()
    ax = y_train.groupby(X_train[cat_col]).mean().plot()
    ax.set_title(f"Relationship between {cat_col} and Target")
    ax.set_ylabel(f"Mean {y_train.name if hasattr(y_train, 'name') else 'Target'}")
    plt.show()
    
    # === PLOT 2: Monotonic relationship for train (encoded) ===
    fig = plt.figure()
    ax = y_train.groupby(encoded_train).mean().plot()
    ax.set_title(f"Monotonic relationship between {cat_col} and Target (Train)\nCorrelation: {train_corr:.3f}")
    ax.set_xlabel(f"{encoding_name} Encoded Values")
    ax.set_ylabel(f"Mean {y_train.name if hasattr(y_train, 'name') else 'Target'}")
    plt.show()
    
    # === PLOT 3: Monotonic relationship for test (encoded) ===
    fig = plt.figure()
    ax = y_test.groupby(encoded_test).mean().plot()
    ax.set_title(f"Monotonic relationship between {cat_col} and Target (Test)\nCorrelation: {test_corr:.3f}")
    ax.set_xlabel(f"{encoding_name} Encoded Values")
    ax.set_ylabel(f"Mean {y_test.name if hasattr(y_test, 'name') else 'Target'}")
    plt.show()
    
    # Check monotonicity (simple check: correlation indicates monotonic relationship)
    monotonic_train = abs(train_corr) > 0.5
    monotonic_test = abs(test_corr) > 0.5
    correlation_preserved = abs(train_corr - test_corr) < 0.15
    
    # Print analysis
    print(f"\n{'='*70}")
    print(f"{encoding_name} Encoding Analysis for '{cat_col}'")
    print(f"{'='*70}")
    print(f"Train correlation: {train_corr:.4f}  {'✓ Strong' if abs(train_corr) > 0.7 else '✓ Moderate' if abs(train_corr) > 0.5 else '⚠ Weak'}")
    print(f"Test correlation:  {test_corr:.4f}  {'✓ Strong' if abs(test_corr) > 0.7 else '✓ Moderate' if abs(test_corr) > 0.5 else '⚠ Weak'}")
    print(f"Correlation difference: {abs(train_corr - test_corr):.4f}")
    print()
    
    if correlation_preserved and monotonic_train and monotonic_test:
        print(f"✓✓ EXCELLENT: Monotonic relationship preserved on test set!")
        print(f"   → {encoding_name} encoding is working well for this variable.")
    elif monotonic_train and not monotonic_test:
        print(f"⚠ WARNING: Train shows monotonic relationship but test doesn't.")
        print(f"   → Consider different encoding method or check for overfitting.")
    elif not monotonic_train:
        print(f"⚠ WARNING: Weak monotonic relationship even on train set.")
        print(f"   → {encoding_name} encoding may not be suitable for this variable.")
        print(f"   → Consider: One-Hot Encoding or different encoding strategy.")
    else:
        print(f"✓ Monotonic relationship present but difference between train/test.")
        print(f"   → Monitor performance, may need regularization.")
    
    print(f"{'='*70}\n")
    
    results = {
        'encoded_train': encoded_train,
        'encoded_test': encoded_test,
        'train_correlation': train_corr,
        'test_correlation': test_corr,
        'monotonic_train': monotonic_train,
        'monotonic_test': monotonic_test,
        'correlation_preserved': correlation_preserved
    }
    
    return fig, results
