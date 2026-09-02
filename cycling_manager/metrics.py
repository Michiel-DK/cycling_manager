import tensorflow as tf

class CustomPrecision(tf.keras.metrics.Metric):
    def __init__(self, class_index, name='custom_precision', **kwargs):
        super(CustomPrecision, self).__init__(name=name, **kwargs)
        self.class_index = class_index
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.predicted_positives = self.add_weight(name='pp', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred_class = tf.expand_dims(tf.cast(tf.argmax(y_pred, axis=-1), tf.float32), axis=-1)
        true_positives = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, self.class_index), tf.equal(y_pred_class, self.class_index)), tf.float32))
        predicted_positives = tf.reduce_sum(tf.cast(tf.equal(y_pred_class, self.class_index), tf.float32))
        self.true_positives.assign_add(true_positives)
        self.predicted_positives.assign_add(predicted_positives)

    def result(self):
        precision = self.true_positives / (self.predicted_positives + tf.keras.backend.epsilon())
        return precision

    def reset_state(self):
        self.true_positives.assign(0.)
        self.predicted_positives.assign(0.)
        
    def get_config(self):
        base_config = super(CustomPrecision, self).get_config()
        base_config.update({'class_index': self.class_index})
        return base_config

    @classmethod
    def from_config(cls, config):
        class_index = config.pop('class_index')
        return cls(class_index, **config)
    
import tensorflow as tf

class CustomRecall(tf.keras.metrics.Metric):
    def __init__(self, class_index, name='custom_recall', **kwargs):
        super(CustomRecall, self).__init__(name=name, **kwargs)
        self.class_index = class_index
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.actual_positives = self.add_weight(name='ap', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred_class = tf.expand_dims(tf.cast(tf.argmax(y_pred, axis=-1), tf.float32), axis=-1)
        true_positives = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, self.class_index), tf.equal(y_pred_class, self.class_index)), tf.float32))
        actual_positives = tf.reduce_sum(tf.cast(tf.equal(y_true, self.class_index), tf.float32))
        self.true_positives.assign_add(true_positives)
        self.actual_positives.assign_add(actual_positives)

    def result(self):
        recall = self.true_positives / (self.actual_positives + tf.keras.backend.epsilon())
        return recall

    def reset_state(self):
        self.true_positives.assign(0.)
        self.actual_positives.assign(0.)
        
    def get_config(self):
        base_config = super(CustomRecall, self).get_config()
        base_config.update({'class_index': self.class_index})
        return base_config

    @classmethod
    def from_config(cls, config):
        class_index = config.pop('class_index')
        return cls(class_index, **config)
