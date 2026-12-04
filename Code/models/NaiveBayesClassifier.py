import numpy as np

category_feature_idx_dict = {
    "data1": [5],
    "data2": [0, 1, 2, 3],
}

class GaussianNaiveBayes:
    def __init__(self, data_name, num_features, num_data):
        self.data_name = data_name
        self.category_feature_idx = category_feature_idx_dict[data_name]
        self.num_features = num_features
        self.num_data = num_data

    def _get_prior(self, data):
        """
        Inputs:
        data : data to calculate prior
            - Type: pandas.core.series.Series
            - Shape: (# of data,)

        Returns:
        prior_pos : P(1), the prior probability of class '1'
        prior_neg : P(0), the prior probability of class '0'

        Description:
        Given the data, calculate the prior probability of class '1' and '0'
        """
        prior_pos= None
        prior_neg =None
        # ========================= EDIT HERE =========================
        prior_pos = (data == 1).sum() / len(data)
        prior_neg = (data == 0).sum() / len(data)
        # =============================================================
        return prior_pos, prior_neg

    def fit(self, train_data):
        """
        Inputs:
        train_data : training data
            - Type: pandas.core.frame.DataFrame
            - Shape: (# of data, # of features + 1)

        Returns:
        None

        Description:
        In this function, fit categorical features with Laplace smoothing (alpha=1) and
        numerical features with their class-wise mean and population standard deviation.
        Keep standard deviations positive (at least 1e-4).
        """

        self.df = train_data

        # Get names of features
        input_features = self.df.columns[:-1]
        output_feature = self.df.columns[-1]

        # Divide data into two classes
        pos_data = self.df[self.df[output_feature] == 1]
        neg_data = self.df[self.df[output_feature] == 0]

        """
        Prior probability
        """
        self.prior_pos, self.prior_neg = self._get_prior(self.df[output_feature])

        """
        Conditional probability 
        """
        self.prob_given_pos, self.prob_given_neg = {}, {}
        self.num_of_attr = [0] * self.num_features

        for idx, fname in enumerate(input_features):
            # Count the number of attributes for each column for category features
            if idx in self.category_feature_idx:
                attribute, count = np.unique(self.df[fname], return_counts=True)

                for attr, cnt in zip(attribute, count):
                    attr = str(int(attr)) if type(attr) == np.float64 else attr

                    self.prob_given_pos[f"{fname}_{attr}"] = 0
                    self.prob_given_neg[f"{fname}_{attr}"] = 0

                self.num_of_attr[idx] = len(attribute)

            # P(x_i | class=1)
            pos_col_data = pos_data[fname]

            if idx in self.category_feature_idx:
                pos_attr, pos_count = np.unique(pos_col_data, return_counts=True)

                for attr, cnt in zip(pos_attr, pos_count):
                    attr = str(int(attr)) if type(attr) == np.float64 else attr

                    # ========================= EDIT HERE =========================
                    # Hint: Don't forget to use Laplacian correction

                    # trying to calculate the probability of the feature value
                    # given the class = 1. The formula is:
                    # P(x_i | class = 1) = (count of x_i in class 1 + 1) / (total count of class 1 + number of unique attributes)
                    k = self.num_of_attr[idx]
                    prob = (cnt + 1) / (len(pos_col_data) + k)
                    # =============================================================
                    self.prob_given_pos[f"{fname}_{attr}"] = round(prob, 4)
            else:
                # ========================= EDIT HERE =========================
                # Calculate the mean and std of the feature given the class:
                # mean:
                mean = pos_col_data.mean()

                # std:
                std = pos_col_data.std(ddof=0)
                std = max(std, 1e-4) # again, Keep standard deviations positive (at least 1e-4)
                # =============================================================
                self.prob_given_pos[f"{fname}_mean"] = round(mean, 4)
                self.prob_given_pos[f"{fname}_std"] = round(std, 4)

            # P(x_i | class=0)
            neg_col_data = neg_data[fname]

            if idx in self.category_feature_idx:
                neg_attr, neg_count = np.unique(neg_col_data, return_counts=True)

                for attr, cnt in zip(neg_attr, neg_count):
                    attr = str(int(attr)) if type(attr) == np.float64 else attr
                    # ========================= EDIT HERE =========================
                    # Hint: Don't forget to use Laplacian correction

                    # trying to calculate the probability of the feature value
                    # given the class = 0. The formula is:
                    # P(x_i | class = 0) = (count of x_i in class 0 + 1) / (total count of class 0 + number of unique attributes)
                    k = self.num_of_attr[idx]
                    prob = (cnt + 1) / (len(neg_col_data) + k)
                    # =============================================================
                    self.prob_given_neg[f"{fname}_{attr}"] = round(prob, 4)
            else:
                # ========================= EDIT HERE =========================
                # Calculate the mean and std of the feature given the class:
                # mean:
                mean = neg_col_data.mean()

                # std:
                std = neg_col_data.std(ddof=0)
                std = max(std, 1e-4) # again, Keep standard deviations positive (at least 1e-4)
                # =============================================================
                self.prob_given_neg[f"{fname}_mean"] = round(mean, 4)
                self.prob_given_neg[f"{fname}_std"] = round(std, 4)

    def predict(self, test_x):
        """
        Inputs:
        test_x : test data
            - Type: pandas.core.series.Series
            - Shape: (# of data, # of features)

        Returns:
        None

        Description:
        In this function, make the prediction for test data using self.prob_given_pos and self.prob_given_neg.
        The part you will implement is to calculate the likelihood. (P(class=1 | X) and P(class=0 | X))
        If you encounter the undefined key of the dictionary (value is 0), you should deal with that using Laplacian.

        Hint:
        Use self.prob_given_pos and self.prob_given_neg
        """

        # Make empty array for prediction
        pred = np.full(len(test_x), None)
        input_features = test_x.columns.values
        input_features = [col for col in test_x.columns if col != 'Label']

        # For each test sample
        for i, test_idx in enumerate(test_x.index):
            row = test_x.loc[test_idx]
            pos_posterior, neg_posterior = 1, 1

            # For each feature
            for feature_idx, fname in enumerate(input_features):
                val = row[fname]

                # Categorical feature
                if feature_idx in self.category_feature_idx:
                    val = str(int(val)) if type(val) == np.float64 else val

                    # ========================= EDIT HERE =========================
                    # Get the probability of the feature value given the class
                    
                    # If the key is in the dict, use the value
                    pos_prob = 0
                    neg_prob = 0
                    k = self.num_of_attr[feature_idx]
                    if self.prob_given_pos.get(f"{fname}_{val}", 0) > 0:
                        pos_prob = self.prob_given_pos[f"{fname}_{val}"]
                    else:
                        num_pos = len(self.df[self.df['Label'] == 1])
                        pos_prob = 1 / (num_pos + k)
                    if self.prob_given_neg.get(f"{fname}_{val}", 0) > 0:
                        neg_prob = self.prob_given_neg[f"{fname}_{val}"]
                    # If the key is not in the dict, use Laplacian correction
                    else:
                        num_neg = len(self.df[self.df['Label'] == 0])
                        neg_prob = 1 / (num_neg + k)     
                    # =============================================================
                # Numerical feature
                else:
                    # ========================= EDIT HERE =========================
                    # Get the mean and std of the feature given the class
                    pos_mean = self.prob_given_pos[f"{fname}_mean"]
                    pos_std = self.prob_given_pos[f"{fname}_std"]
                    neg_mean = self.prob_given_neg[f"{fname}_mean"]
                    neg_std = self.prob_given_neg[f"{fname}_std"]
                    # =============================================================

                    # Calculate the probability of the feature value given the class using Gaussian distribution
                    pos_prob = self._gaussian_prob(float(val), pos_mean, pos_std)
                    neg_prob = self._gaussian_prob(float(val), neg_mean, neg_std)

                # ========================= EDIT HERE =========================
                # Get posterior using Bayes rule - Likelihood
                # P(x | c) -> 독립임을 가정하고 곱해준다!
                pos_posterior *= pos_prob
                neg_posterior *= neg_prob
                # =============================================================

            # ========================= EDIT HERE =========================
            # Get posterior using Bayes rule - Prior probability
            # posterior, P(c|x) ∝ P(x|c) × P(c)
            pos_posterior = pos_posterior * self.prior_pos
            neg_posterior = neg_posterior * self.prior_neg
            # =============================================================

            # Final prediction
            pred[i] = 1 if pos_posterior > neg_posterior else 0

        return pred

    def _gaussian_prob(self, x, mean, std):
        """
        Inputs:
        x : value of feature
        mean : mean of x
        std : standard deviation of x

        Returns:
        prob : p(x) ~ N(μ, σ^2) (probability of x given mean and std)

        Description:
        Calculate the probability of x given mean and std using Gaussian distribution.
        """
        # ========================= EDIT HERE =========================
        # p(x|μ,σ²) = 1/√(2πσ²) · exp(−(x−μ)²/(2σ²))
        ret = (1 / (np.sqrt(2 * np.pi * std ** 2))) * np.exp(-((x - mean) ** 2) / (2 * std ** 2))
        # =============================================================
        return ret